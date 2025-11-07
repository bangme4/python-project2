import json
import os
from datetime import datetime, timedelta
from threading import Lock, Thread
from typing import Any, Dict, List, Optional

import pandas as pd
from kivy.app import App
from kivy.clock import Clock
from kivy.core.window import Window
from kivy.utils import platform
from plyer import notification
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor


APP_NAME = "Deadline"
DATA_FILE = "tasks.json"


def is_mobile_platform() -> bool:
    return platform in ("android", "ios")


class TaskStore:
    def __init__(self, data_path: str):
        self.data_path = data_path
        self.tasks: List[Dict[str, Any]] = []
        self._ensure_storage()
        self.load()

    def _ensure_storage(self) -> None:
        base_dir = os.path.dirname(self.data_path)
        if base_dir and not os.path.exists(base_dir):
            os.makedirs(base_dir, exist_ok=True)
        if not os.path.exists(self.data_path):
            with open(self.data_path, "w", encoding="utf-8") as f:
                json.dump({"tasks": []}, f, indent=2)

    def load(self) -> None:
        try:
            with open(self.data_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.tasks = data.get("tasks", [])
        except Exception:
            self.tasks = []

    def save(self) -> None:
        with open(self.data_path, "w", encoding="utf-8") as f:
            json.dump({"tasks": self.tasks}, f, indent=2)

    def add_task(self, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        title = payload.get("title", "").strip()
        due_iso = payload.get("due")
        for t in self.tasks:
            if (
                not t.get("done")
                and t.get("title", "").strip().lower() == title.lower()
                and t.get("due") == due_iso
            ):
                return None

        task = {
            "id": int(datetime.now().timestamp() * 1000),
            "title": title,
            "details": payload.get("details", "").strip(),
            "due": due_iso,
            "created": datetime.now().isoformat(),
            "done": False,
            "course": payload.get("course", ""),
            "assignment_type": payload.get("assignment_type", ""),
            "date_assigned": payload.get("date_assigned"),
            "difficulty": payload.get("difficulty"),
            "predicted_hours": payload.get("predicted_hours"),
            "time_spent": payload.get("time_spent"),
        }
        self.tasks.append(task)
        self.save()
        return task

    def remove_task(self, task_id: int) -> None:
        self.tasks = [t for t in self.tasks if t.get("id") != task_id]
        self.save()

    def toggle_done(self, task_id: int) -> None:
        for t in self.tasks:
            if t.get("id") == task_id:
                t["done"] = not bool(t.get("done"))
                break
        self.save()

    def upcoming_summary(self) -> dict:
        now = datetime.now()
        today_end = datetime(now.year, now.month, now.day, 23, 59, 59)
        tomorrow_end = today_end + timedelta(days=1)

        overdue = 0
        due_today = 0
        due_tomorrow = 0
        active = [t for t in self.tasks if not t.get("done")]
        for t in active:
            try:
                due = datetime.fromisoformat(t.get("due"))
            except Exception:
                continue
            if due < now:
                overdue += 1
            elif due <= today_end:
                due_today += 1
            elif due <= tomorrow_end:
                due_tomorrow += 1

        return {
            "total": len(active),
            "overdue": overdue,
            "today": due_today,
            "tomorrow": due_tomorrow,
        }


def notify(title: str, message: str) -> None:
    try:
        notification.notify(title=title, message=message, app_name=APP_NAME, timeout=7)
    except Exception:
        pass


class DeadlineMainApp(App):
    title = APP_NAME

    def build(self):
        if not is_mobile_platform():
            Window.size = (360, 640)

        self.store = TaskStore(DATA_FILE)

        from kivy.lang import Builder

        self.root = Builder.load_file("iredui.kv")
        try:
            self.main_screen = self.root.get_screen("main")
        except Exception:
            self.main_screen = None

        self.estimator = WorkloadEstimator()
        self._train_event = None
        self._schedule_estimator_train(0.1)
        self._refresh_list()

        try:
            self.root.current = "splash"
        except Exception:
            pass
        Clock.schedule_once(lambda *_: setattr(self.root, "current", "main"), 3)

        self._schedule_daily_reminder(hour=8, minute=0)

        Clock.schedule_once(lambda *_: self._send_summary_notification(gentle=True), 2)
        return self.root

    # ---- UI callbacks ----
    def add_task_from_ui(self):
        ids = self.main_screen.ids if self.main_screen else self.root.ids
        title_input = ids.title_input
        details_input = ids.details_input
        due_input = ids.due_input
        course_input = ids.course_input
        type_input = ids.type_input
        assigned_input = ids.assigned_input
        difficulty_input = ids.difficulty_input
        time_spent_input = ids.time_spent_input
        prediction_label = ids.prediction_label

        title = title_input.text.strip()
        details = details_input.text.strip()
        due_text = due_input.text.strip()
        course = course_input.text.strip()
        assignment_type = type_input.text.strip()
        assigned_text = assigned_input.text.strip()
        difficulty_text = difficulty_input.text.strip()
        time_spent_text = time_spent_input.text.strip()

        if not title or not due_text:
            notify("Missing info", "Please provide a title and due date/time.")
            return

        due_dt = self._parse_due(due_text)
        if not due_dt:
            notify("Invalid date", "Use YYYY-MM-DD or YYYY-MM-DD HH:MM (24h)")
            return

        assigned_dt = self._parse_date(assigned_text) or datetime.now()

        difficulty = self._safe_float(difficulty_text)
        if difficulty is None:
            difficulty = 3.0
        difficulty = max(1.0, min(5.0, difficulty))

        predicted_hours = self.estimator.predict(
            {
                "course": course,
                "assignment_type": assignment_type,
                "details": details,
                "due": due_dt,
                "date_assigned": assigned_dt,
                "difficulty": difficulty,
            }
        )

        time_spent = self._safe_float(time_spent_text)

        added_task = self.store.add_task(
            {
                "title": title,
                "details": details,
                "due": due_dt.isoformat(),
                "course": course,
                "assignment_type": assignment_type,
                "date_assigned": assigned_dt.isoformat(),
                "difficulty": difficulty,
                "predicted_hours": predicted_hours,
                "time_spent": time_spent,
            }
        )

        if added_task is None:
            notify("Duplicate", "A task with the same title and due date already exists.")
            return

        if time_spent is not None:
            self._schedule_estimator_train(0.2)

        title_input.text = ""
        details_input.text = ""
        course_input.text = ""
        type_input.text = ""
        assigned_input.text = ""
        difficulty_input.text = "3"
        time_spent_input.text = ""

        self._refresh_list()
        prediction_label.text = f"Predicted effort: {predicted_hours:.1f} h"
        self._check_workload_warning(due_dt, predicted_hours)
        self._send_summary_notification(gentle=True)

    def remove_task_from_ui(self, task_id: int):
        self.store.remove_task(task_id)
        self._refresh_list()
        self._schedule_estimator_train(0.3)

    def toggle_task_from_ui(self, task_id: int):
        self.store.toggle_done(task_id)
        self._refresh_list()

    def quick_due_plus_days(self, days: int):
        ids = self.main_screen.ids if self.main_screen else self.root.ids
        due_input = ids.due_input
        dt = datetime.now() + timedelta(days=days)
        due_input.text = dt.strftime("%Y-%m-%d 23:59")

    # ---- Helpers ----
    def _parse_due(self, text: str):
        text = text.strip()
        for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d"):
            try:
                dt = datetime.strptime(text, fmt)
                if fmt == "%Y-%m-%d":
                    dt = datetime(dt.year, dt.month, dt.day, 23, 59)
                return dt
            except ValueError:
                continue
        return None

    def _parse_date(self, text: str) -> Optional[datetime]:
        if not text:
            return None
        for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y"):
            try:
                dt = datetime.strptime(text, fmt)
                return datetime(dt.year, dt.month, dt.day, 0, 0)
            except ValueError:
                continue
        return None

    def _safe_float(self, text: str) -> Optional[float]:
        try:
            return float(text)
        except (TypeError, ValueError):
            return None

    def _refresh_list(self):
        tasks = list(self.store.tasks)

        def sort_key(t):
            done = bool(t.get("done"))
            try:
                due = datetime.fromisoformat(t.get("due"))
            except Exception:
                due = datetime.max
            return (done, due)

        tasks.sort(key=sort_key)
        view_items: List[Dict[str, Any]] = []
        now = datetime.now()
        updated = False
        for t in tasks:
            try:
                due_dt = datetime.fromisoformat(t.get("due"))
            except Exception:
                due_dt = None
            remaining = ""
            if due_dt is not None:
                delta = due_dt - now
                if delta.total_seconds() < 0:
                    remaining = "OVERDUE"
                else:
                    days = delta.days
                    hours = int(delta.seconds // 3600)
                    remaining = f"{days}d {hours}h left"

            raw_course = t.get("course", "") or "—"
            raw_type = t.get("assignment_type", "") or "—"

            course_label = f"Course: {raw_course}" if raw_course != "—" else "Course: —"
            type_label = f"Type: {raw_type}" if raw_type != "—" else "Type: —"

            predicted = t.get("predicted_hours")
            if predicted is None:
                predicted = self.estimator.predict(
                    {
                        "course": raw_course if raw_course != "—" else "",
                        "assignment_type": raw_type if raw_type != "—" else "",
                        "details": t.get("details", ""),
                        "due": due_dt or datetime.now(),
                        "date_assigned": self._parse_date_from_task(t),
                        "difficulty": t.get("difficulty", 3),
                    }
                )
                t["predicted_hours"] = predicted
                updated = True

            time_spent = t.get("time_spent")
            if isinstance(time_spent, (int, float)):
                time_spent_label = f"Actual: {float(time_spent):.1f} h"
            elif self._is_float(time_spent):
                time_spent_label = f"Actual: {float(time_spent):.1f} h"
            else:
                time_spent_label = "Actual: —"

            try:
                difficulty = float(t.get("difficulty", 0))
            except (TypeError, ValueError):
                difficulty = 0
            difficulty_label = f"Difficulty: {difficulty:.1f}" if difficulty else "Difficulty: —"

            view_items.append(
                {
                    "task_id": t.get("id"),
                    "title": t.get("title", ""),
                    "details": t.get("details", ""),
                    "due": (due_dt.strftime("%Y-%m-%d %H:%M") if due_dt else "-"),
                    "remaining": remaining,
                    "done": bool(t.get("done")),
                    "course": course_label,
                    "assignment_type": type_label,
                    "predicted_label": f"Predicted: {predicted:.1f} h" if predicted is not None else "Predicted: —",
                    "time_spent_label": time_spent_label,
                    "difficulty_label": difficulty_label,
                }
            )

        if updated:
            self.store.save()

        ids = self.main_screen.ids if getattr(self, "main_screen", None) else self.root.ids
        ids.task_list.data = view_items

    def _is_float(self, value: Any) -> bool:
        try:
            float(value)
            return True
        except (TypeError, ValueError):
            return False

    def _schedule_estimator_train(self, delay: float = 0.0) -> None:
        if hasattr(self, "_train_event") and self._train_event is not None:
            self._train_event.cancel()
        self._train_event = Clock.schedule_once(self._start_estimator_training, delay)

    def _start_estimator_training(self, *_):
        self._train_event = None
        tasks_snapshot = [dict(t) for t in self.store.tasks]

        def runner():
            self.estimator.train(tasks_snapshot)

        Thread(target=runner, daemon=True).start()

    def _schedule_daily_reminder(self, hour: int = 8, minute: int = 0):
        now = datetime.now()
        target = datetime(now.year, now.month, now.day, hour, minute)
        if target <= now:
            target = target + timedelta(days=1)
        seconds_until = (target - now).total_seconds()
        Clock.schedule_once(lambda *_: self._on_daily_reminder(hour, minute), seconds_until)

    def _on_daily_reminder(self, hour: int, minute: int):
        self._send_summary_notification()
        Clock.schedule_once(lambda *_: self._on_daily_reminder(hour, minute), 24 * 3600)

    def _send_summary_notification(self, gentle: bool = False):
        summary = self.store.upcoming_summary()
        if summary["total"] == 0 and gentle:
            return
        parts = []
        if summary["overdue"]:
            parts.append(f"Overdue: {summary['overdue']}")
        if summary["today"]:
            parts.append(f"Due today: {summary['today']}")
        if summary["tomorrow"]:
            parts.append(f"Due tomorrow: {summary['tomorrow']}")
        if not parts:
            parts.append(f"Active tasks: {summary['total']}")
        notify(f"{APP_NAME} – daily reminder", ", ".join(parts))

    def _parse_date_from_task(self, task: Dict[str, Any]) -> datetime:
        date_assigned = task.get("date_assigned")
        if date_assigned:
            try:
                return datetime.fromisoformat(date_assigned)
            except ValueError:
                pass
        try:
            due = datetime.fromisoformat(task.get("due"))
        except Exception:
            due = datetime.now()
        return due - timedelta(days=1)

    def _check_workload_warning(self, due_dt: datetime, predicted_hours: float) -> None:
        if not due_dt:
            return
        same_day_total = 0.0
        for t in self.store.tasks:
            if t.get("done"):
                continue
            try:
                t_due = datetime.fromisoformat(t.get("due"))
            except Exception:
                continue
            if t_due.date() != due_dt.date():
                continue
            val = t.get("predicted_hours")
            if isinstance(val, (int, float)):
                same_day_total += float(val)
            elif self._is_float(val):
                same_day_total += float(val)
        same_day_total = max(0.0, same_day_total)
        if same_day_total >= 6:
            notify(
                "Workload warning",
                f"Predicted {same_day_total:.1f}h due on {due_dt.strftime('%Y-%m-%d')}. Consider starting early.",
            )


class WorkloadEstimator:
    def __init__(self):
        self.pipeline: Optional[Pipeline] = None
        self._lock = Lock()

    def train(self, tasks: List[Dict[str, Any]]) -> None:
        rows: List[Dict[str, Any]] = []
        for t in tasks:
            time_spent = t.get("time_spent")
            if time_spent is None:
                continue
            try:
                time_val = float(time_spent)
            except (TypeError, ValueError):
                continue
            feature_row = self._task_to_features(t)
            feature_row["time_spent"] = time_val
            rows.append(feature_row)

        if len(rows) < 3:
            with self._lock:
                self.pipeline = None
            return

        df = pd.DataFrame(rows)
        X = df.drop(columns=["time_spent"])
        y = df["time_spent"]

        transformer = ColumnTransformer(
            transformers=[
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore"),
                    ["course", "assignment_type"],
                ),
                (
                    "num",
                    "passthrough",
                    ["description_length", "days_available", "difficulty"],
                ),
            ]
        )

        model = DecisionTreeRegressor(random_state=42, max_depth=5)
        pipeline = Pipeline([("prep", transformer), ("model", model)])
        pipeline.fit(X, y)

        with self._lock:
            self.pipeline = pipeline

    def predict(self, data: Dict[str, Any]) -> float:
        features = self._task_features_from_input(data)
        with self._lock:
            pipeline = self.pipeline

        if pipeline is None:
            return self._fallback_prediction(features)
        df = pd.DataFrame([features])
        try:
            pred = float(pipeline.predict(df)[0])
        except Exception:
            pred = self._fallback_prediction(features)
        return max(0.5, round(pred, 1))

    def _task_to_features(self, task: Dict[str, Any]) -> Dict[str, Any]:
        try:
            due = datetime.fromisoformat(task.get("due"))
        except Exception:
            due = datetime.now()
        date_assigned = task.get("date_assigned")
        if date_assigned:
            try:
                assigned_dt = datetime.fromisoformat(date_assigned)
            except ValueError:
                assigned_dt = due - timedelta(days=1)
        else:
            assigned_dt = due - timedelta(days=1)

        difficulty = task.get("difficulty", 3)
        try:
            difficulty = float(difficulty)
        except (TypeError, ValueError):
            difficulty = 3.0

        return {
            "course": task.get("course", ""),
            "assignment_type": task.get("assignment_type", ""),
            "description_length": len(task.get("details", "")),
            "days_available": max(0, (due - assigned_dt).days or 0),
            "difficulty": difficulty,
        }

    def _task_features_from_input(self, data: Dict[str, Any]) -> Dict[str, Any]:
        due = data.get("due") or datetime.now()
        date_assigned = data.get("date_assigned") or (due - timedelta(days=1))
        if isinstance(date_assigned, str):
            try:
                date_assigned = datetime.fromisoformat(date_assigned)
            except ValueError:
                date_assigned = due - timedelta(days=1)
        difficulty = data.get("difficulty", 3)
        try:
            difficulty = float(difficulty)
        except (TypeError, ValueError):
            difficulty = 3.0

        return {
            "course": data.get("course", ""),
            "assignment_type": data.get("assignment_type", ""),
            "description_length": len(data.get("details", "")),
            "days_available": max(0, (due - date_assigned).days or 0),
            "difficulty": difficulty,
        }

    def _fallback_prediction(self, features: Dict[str, Any]) -> float:
        base = 1.5
        base += features.get("description_length", 0) / 180.0
        base += max(0.0, features.get("difficulty", 3) - 3) * 0.7
        days_available = features.get("days_available", 0)
        if days_available <= 1:
            base += 1.0
        return max(1.0, round(base, 1))


if __name__ == "__main__":
    DeadlineMainApp().run()
