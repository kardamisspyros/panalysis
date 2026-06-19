from __future__ import annotations

from datetime import date, datetime
from typing import Annotated, Any, List, Literal, Union

from pydantic import BaseModel, Field, field_validator, model_validator


def _parse_date(v: Any) -> date:
    if isinstance(v, date) and not isinstance(v, datetime):
        return v
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, str):
        if not v.strip():
            return date.today()
        for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%m/%d/%Y"):
            try:
                return datetime.strptime(v, fmt).date()
            except ValueError:
                continue
    raise ValueError(f"Cannot parse date: {v!r}")


class StockPosition(BaseModel):
    ticker: str
    position_type: Literal["stock", "etf"]
    shares: float = Field(..., gt=0)
    avg_cost: float = Field(..., gt=0)
    entry_date: date
    currency: str = "USD"

    @field_validator("entry_date", mode="before")
    @classmethod
    def _parse_entry_date(cls, v: Any) -> date:
        return _parse_date(v)


class OptionPosition(BaseModel):
    ticker: str
    position_type: Literal["option"]
    option_type: Literal["call", "put"]
    strike: float = Field(..., gt=0)
    expiry: date
    contracts: int = Field(..., gt=0)
    avg_cost: float = Field(..., ge=0)
    entry_date: date
    currency: str = "USD"

    @field_validator("entry_date", "expiry", mode="before")
    @classmethod
    def _parse_dates(cls, v: Any) -> date:
        return _parse_date(v)


Position = Annotated[
    Union[StockPosition, OptionPosition],
    Field(discriminator="position_type"),
]


class Portfolio(BaseModel):
    portfolio_id: str
    capital: float = Field(..., gt=0)
    currency: str = "USD"
    created_at: date
    positions: List[Position] = Field(default_factory=list)

    @model_validator(mode="after")
    def no_duplicate_type_ticker(self) -> "Portfolio":
        seen: set[tuple[str, str]] = set()
        for pos in self.positions:
            key = (pos.ticker.upper(), pos.position_type)
            if key in seen:
                raise ValueError(
                    f"Duplicate ticker '{pos.ticker}' with position_type "
                    f"'{pos.position_type}'"
                )
            seen.add(key)
        return self

    def open_positions(self) -> List[Position]:
        return list(self.positions)
