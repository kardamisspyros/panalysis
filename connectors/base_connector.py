from __future__ import annotations

from abc import ABC, abstractmethod

from analytics.portfolio_schema import Portfolio


class BaseConnector(ABC):

    @property
    @abstractmethod
    def source_name(self) -> str: ...

    @abstractmethod
    def get_portfolio(self) -> tuple[Portfolio, dict]: ...
