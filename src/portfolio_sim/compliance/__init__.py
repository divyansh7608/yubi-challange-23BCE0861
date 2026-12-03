"""Compliance layer: rules as code, the ComplianceGate (sole issuer of approvals) and the
daily ComplianceMonitor. Deterministic plain code — never an LLM."""

from portfolio_sim.compliance.config import (
    ComplianceConfig,
    ExecutionCostConfig,
    RiskModelConfig,
    compliance_config_from_mapping,
    load_compliance_config,
)
from portfolio_sim.compliance.context import AccountContext, MarketContext, reserve_required
from portfolio_sim.compliance.corrective import corrective_orders
from portfolio_sim.compliance.gate import (
    BatchEvaluator,
    ComplianceGate,
    is_class_min,
    max_passing_quantity,
    with_quantity,
)
from portfolio_sim.compliance.monitor import (
    ComplianceMonitor,
    CureRecord,
    DeviationRecord,
    OpenBreach,
)
from portfolio_sim.compliance.projection import (
    ProjectedState,
    Valuation,
    canonical_order,
    class_weights,
    issuer_weights,
    project,
    sector_weights,
    state_of,
)
from portfolio_sim.compliance.risk_model import (
    Covariance,
    estimate_covariance,
    portfolio_volatility,
    prior_covariance,
)
from portfolio_sim.compliance.rules import (
    RULE_REGISTRY,
    BandRule,
    HardRule,
    Rule,
    RuleContext,
    default_rules,
)
from portfolio_sim.compliance.violations import (
    GateDecision,
    PassiveBreach,
    PermittedDeviation,
    Rejection,
    Repair,
    RuleKind,
    Violation,
)

__all__ = [
    "RULE_REGISTRY",
    "AccountContext",
    "BandRule",
    "BatchEvaluator",
    "ComplianceConfig",
    "ComplianceGate",
    "ComplianceMonitor",
    "Covariance",
    "CureRecord",
    "DeviationRecord",
    "ExecutionCostConfig",
    "GateDecision",
    "HardRule",
    "MarketContext",
    "OpenBreach",
    "PassiveBreach",
    "PermittedDeviation",
    "ProjectedState",
    "Rejection",
    "Repair",
    "RiskModelConfig",
    "Rule",
    "RuleContext",
    "RuleKind",
    "Valuation",
    "Violation",
    "canonical_order",
    "class_weights",
    "compliance_config_from_mapping",
    "corrective_orders",
    "default_rules",
    "estimate_covariance",
    "is_class_min",
    "issuer_weights",
    "load_compliance_config",
    "max_passing_quantity",
    "portfolio_volatility",
    "prior_covariance",
    "project",
    "reserve_required",
    "sector_weights",
    "state_of",
    "with_quantity",
]
