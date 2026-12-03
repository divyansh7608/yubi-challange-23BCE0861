"""Small hand-built domain objects shared by the domain unit tests."""

from decimal import Decimal

from portfolio_sim.domain import (
    IPS,
    AllocationBand,
    Asset,
    AssetClass,
    Client,
    LiquidityNeed,
    MarketCap,
    RiskProfile,
)

D = Decimal


def make_assets() -> dict[str, Asset]:
    """A 5-instrument universe: liquid fund, gsec, corp bond, two equities of one issuer group."""
    assets = [
        Asset(id="LIQUID_FUND", name="Liquid Fund", asset_class=AssetClass.CASH,
              sector="CASH", issuer="AMC_A", risk_score=1, avg_daily_volume=1_000_000),
        Asset(id="GSEC_10Y", name="G-Sec 10Y", asset_class=AssetClass.GOVT_BOND,
              sector="SOVEREIGN", issuer="GOI", risk_score=2, rating="SOV",
              avg_daily_volume=500_000),
        Asset(id="AAA_CORP_1", name="AAA Corp 1", asset_class=AssetClass.CORP_BOND,
              sector="FINANCIALS", issuer="BANKCO", risk_score=2, rating="AAA",
              avg_daily_volume=50_000),
        Asset(id="BANK_EQ", name="Bank Equity", asset_class=AssetClass.EQUITY,
              sector="FINANCIALS", issuer="BANKCO", risk_score=3,
              market_cap=MarketCap.LARGE, avg_daily_volume=200_000),
        Asset(id="TOBACCO_EQ", name="Tobacco Equity", asset_class=AssetClass.EQUITY,
              sector="TOBACCO", issuer="SMOKECO", risk_score=4,
              market_cap=MarketCap.MID, avg_daily_volume=80_000),
    ]
    return {a.id: a for a in assets}


def make_bands() -> dict[AssetClass, AllocationBand]:
    """Bands whose targets sum to exactly 1."""
    return {
        AssetClass.CASH: AllocationBand(target=D("0.10"), min=D("0.05"), max=D("0.20")),
        AssetClass.GOVT_BOND: AllocationBand(target=D("0.30"), min=D("0.20"), max=D("0.40")),
        AssetClass.CORP_BOND: AllocationBand(target=D("0.20"), min=D("0.10"), max=D("0.30")),
        AssetClass.EQUITY: AllocationBand(target=D("0.35"), min=D("0.25"), max=D("0.45")),
        AssetClass.GOLD: AllocationBand(target=D("0.05"), min=D("0"), max=D("0.10")),
    }


def ips_kwargs() -> dict[str, object]:
    """Valid IPS keyword arguments (copy and tweak to build invalid variants)."""
    return {
        "bands": make_bands(),
        "max_issuer_weight": D("0.15"),
        "max_sector_weight": D("0.30"),
        "min_cash_weight": D("0.05"),
        "max_monthly_turnover": D("0.20"),
        "max_portfolio_volatility": D("0.12"),
        "excluded_sectors": frozenset({"TOBACCO"}),
        "liquidity_needs": (
            LiquidityNeed(day=30, amount=D("50000.00")),
            LiquidityNeed(day=90, amount=D("20000.00")),
        ),
    }


def make_ips() -> IPS:
    """A valid moderate-style IPS."""
    return IPS(**ips_kwargs())  # type: ignore[arg-type]


def make_client() -> Client:
    """A valid moderate client."""
    return Client(client_id="C001", name="Test Client", risk_profile=RiskProfile.MODERATE,
                  max_risk_score=3, ips=make_ips())
