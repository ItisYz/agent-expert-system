"""不依赖 LLM Key 的核心单元测试。"""

from __future__ import annotations

import math

import pytest

from app.embeddings import HashingEmbeddings, cosine_similarity
from app.schemas import DiagnosisReport, EvidenceItem, ProbableCause, RecommendedAction
from app.telemetry import TelemetryService
from app.tools import safe_eval


def test_hash_embeddings_returns_normalized_vectors() -> None:
    embeddings = HashingEmbeddings(dimensions=128)
    vector = embeddings.embed_query("离心泵振动超标")
    assert len(vector) == 128
    assert math.isclose(sum(value * value for value in vector), 1.0, rel_tol=1e-6)


def test_hash_embeddings_prefers_related_text() -> None:
    embeddings = HashingEmbeddings(dimensions=512)
    query = embeddings.embed_query("离心泵振动超标，轴承温度 86 度")
    related = embeddings.embed_query("泵振动大，轴承发热，需检查对中")
    unrelated = embeddings.embed_query("空压机排气温度高，冷却器结垢")
    assert cosine_similarity(query, related) > cosine_similarity(query, unrelated)


def test_safe_eval_supports_engineering_math() -> None:
    assert safe_eval("120 * 0.85") == pytest.approx(102.0)
    assert safe_eval("sqrt(3**2 + 4**2)") == pytest.approx(5.0)
    assert safe_eval("max(1, 2, 3)") == 3.0


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('dir')",
        "open('x')",
        "x + 1",
        "2 ** 100",
        "1 / 0",
    ],
)
def test_safe_eval_rejects_dangerous_input(expression: str) -> None:
    with pytest.raises(ValueError):
        safe_eval(expression)


def test_telemetry_detects_p101_alarm() -> None:
    from app.config import get_settings

    telemetry = TelemetryService(get_settings())
    p101 = telemetry.get("P-101")
    assert p101["overall_level"] == "alarm"
    assert p101["abnormal_count"] >= 2
    levels = {row["sensor"]: row["level"] for row in p101["sensor_assessment"]}
    assert levels["vibration_mm_s"] == "alarm"
    assert levels["bearing_temp_c"] == "alarm"
    # 流量低属于“越低越差”，118 只到预警，不应误判为报警
    assert levels["flow_m3_h"] == "warning"


def test_diagnosis_report_schema() -> None:
    report = DiagnosisReport(
        equipment_id="P-101",
        summary="振动与轴承温度双超报警，存在轴承失效风险",
        risk_level="高",
        probable_causes=[
            ProbableCause(
                cause="联轴器对中不良",
                likelihood="高",
                rationale="2× 转频振动明显，历史维修记录显示对中偏差。",
            )
        ],
        evidence=[
            EvidenceItem(
                source="01_离心泵运维手册.md",
                quote="振动 ≥ 4.5 mm/s 报警；≥ 7.1 mm/s 停机检查",
            )
        ],
        recommended_actions=[
            RecommendedAction(
                action="立即降负荷并安排停机检查",
                priority="立即",
                expected_effect="避免轴承抱轴",
            )
        ],
        confidence=0.86,
        need_human_review=True,
    )
    assert report.risk_level == "高"
    assert report.evidence[0].source.endswith(".md")
