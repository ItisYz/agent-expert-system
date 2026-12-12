"""模拟设备遥测服务：从 data/equipment.json 读取实时传感器数据并做阈值判定。"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from app.config import Settings


class TelemetryService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._equipment: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        path: Path = self.settings.equipment_file
        if not path.exists():
            raise FileNotFoundError(f"设备数据文件不存在：{path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        self._site = payload.get("site", "示范工厂")
        self._updated_at = payload.get("updated_at", "")
        self._equipment = payload.get("equipment", [])

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def list_equipment(self) -> list[dict[str, Any]]:
        result = []
        for item in self._equipment:
            assessed = self._assess(item)
            result.append(
                {
                    "id": item["id"],
                    "name": item["name"],
                    "type": item.get("type", ""),
                    "location": item.get("location", ""),
                    "status": item.get("status", "未知"),
                    "overall_level": assessed["overall_level"],
                    "abnormal_count": assessed["abnormal_count"],
                    "updated_at": self._updated_at,
                }
            )
        return result

    def get(self, equipment_id: str) -> dict[str, Any]:
        needle = equipment_id.strip().upper()
        for item in self._equipment:
            if item["id"].upper() == needle:
                return self._assess(item)
        available = ", ".join(item["id"] for item in self._equipment)
        raise ValueError(f"未找到设备 {equipment_id!r}。可用设备：{available}")

    def site_info(self) -> dict[str, Any]:
        return {
            "site": self._site,
            "updated_at": self._updated_at,
            "equipment_count": len(self._equipment),
        }

    # ------------------------------------------------------------------
    # 阈值评估
    # ------------------------------------------------------------------
    def _assess(self, item: dict[str, Any]) -> dict[str, Any]:
        equipment = deepcopy(item)
        thresholds = equipment.get("thresholds", {})
        sensors = equipment.get("sensors", {})
        assessments: list[dict[str, Any]] = []

        rank = {"normal": 0, "warning": 1, "alarm": 2}
        overall = "normal"

        for sensor_name, value in sensors.items():
            rule = thresholds.get(sensor_name, {})
            warning = rule.get("warning")
            alarm = rule.get("alarm")
            direction = str(rule.get("direction", "high")).lower()
            level = "normal"
            label = "正常"
            if isinstance(value, (int, float)):
                if direction == "low":
                    if alarm is not None and value <= alarm:
                        level, label = "alarm", "报警"
                    elif warning is not None and value <= warning:
                        level, label = "warning", "预警"
                else:
                    if alarm is not None and value >= alarm:
                        level, label = "alarm", "报警"
                    elif warning is not None and value >= warning:
                        level, label = "warning", "预警"
            if rank[level] > rank[overall]:
                overall = level
            assessments.append(
                {
                    "sensor": sensor_name,
                    "value": value,
                    "unit": rule.get("unit", ""),
                    "warning": warning,
                    "alarm": alarm,
                    "direction": direction,
                    "level": level,
                    "label": label,
                }
            )

        equipment["sensor_assessment"] = assessments
        equipment["overall_level"] = overall
        equipment["overall_label"] = {"normal": "正常", "warning": "预警", "alarm": "报警"}[overall]
        equipment["abnormal_count"] = sum(1 for row in assessments if row["level"] != "normal")
        abnormal = [
            f"{row['sensor']}={row['value']}{row['unit']} ({row['label']})"
            for row in assessments
            if row["level"] != "normal"
        ]
        equipment["alarm_summary"] = "；".join(abnormal) if abnormal else "所有监测项均在正常范围"
        equipment["site"] = self._site
        equipment["data_updated_at"] = self._updated_at
        return equipment

    def to_json(self, equipment_id: str) -> str:
        return json.dumps(self.get(equipment_id), ensure_ascii=False, indent=2)
