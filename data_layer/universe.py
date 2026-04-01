from __future__ import annotations

from dataclasses import dataclass, field

from core.config import EngineConfig


@dataclass
class UniverseManager:
    config: EngineConfig
    seed_symbols: tuple[str, ...] = ()
    last_refresh_timestamp: float = 0.0
    current_universe: tuple[str, ...] = field(default_factory=tuple)

    def refresh(
        self,
        timestamp: float,
        liquidity_snapshots: dict[str, dict[str, float | str]] | None = None,
    ) -> tuple[str, ...]:
        liquidity_snapshots = liquidity_snapshots or {}
        should_refresh = (
            not self.current_universe
            or (timestamp - self.last_refresh_timestamp) >= self.config.universe_refresh_seconds
        )
        if should_refresh:
            self.current_universe = self._bootstrap_universe()
            self.last_refresh_timestamp = timestamp
        liquid_symbols = sorted(
            (
                symbol
                for symbol, snapshot in liquidity_snapshots.items()
                if float(snapshot.get("volume", 0.0)) >= 100_000.0
                and float(snapshot.get("price", 0.0)) >= 1.0
            ),
            key=lambda symbol: float(liquidity_snapshots[symbol].get("volume", 0.0)),
            reverse=True,
        )
        merged = list(dict.fromkeys([*liquid_symbols, *self.current_universe]))
        limited = merged[: self.config.max_universe_size]
        if len(limited) < self.config.min_universe_size:
            limited.extend(self._bootstrap_universe()[len(limited) : self.config.min_universe_size])
        self.current_universe = tuple(limited[: self.config.max_universe_size])
        return self.current_universe

    def _bootstrap_universe(self) -> tuple[str, ...]:
        if self.seed_symbols:
            seed = list(dict.fromkeys(self.seed_symbols))
        else:
            seed = [
                f"{self.config.bootstrap_universe_prefix}{index:04d}"
                for index in range(1, self.config.min_universe_size + 1)
            ]
        return tuple(seed[: self.config.max_universe_size])
