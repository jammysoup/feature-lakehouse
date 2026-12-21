"""Deterministic multi-entity B2B Engineering SaaS telemetry simulator."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from feature_lakehouse.simulator.profiles import SimulationProfile, get_profile
from feature_lakehouse.simulator.schemas import (
    EMPLOYEE_BANDS,
    INDUSTRY_SEGMENTS,
    MODULE_ACTIONS,
    PLAN_TIERS,
    REGIONS,
    TELEMETRY_MODULES,
    TICKET_CATEGORIES,
    FaultLedger,
    FeedSummary,
    SimulationConfig,
    SimulationManifest,
)

CLIENT_VERSIONS: tuple[str, ...] = ("2.14.0", "2.15.1", "2.16.0", "3.0.0-rc1")
EDGE_POPS: tuple[str, ...] = ("ord-01", "iad-02", "sjc-01", "fra-01", "lhr-02")

ORG_PREFIXES: tuple[str, ...] = (
    "Apex",
    "Meridian",
    "Northstar",
    "Solstice",
    "Keystone",
    "Vanguard",
    "Cascade",
    "Summit",
    "Helios",
    "Ironwood",
    "Prairie",
    "Atlas",
)

ORG_SUFFIXES: tuple[str, ...] = (
    "Power Systems",
    "Grid Engineering",
    "Energy Partners",
    "Renewables Corp",
    "Infrastructure Group",
    "Utilities Consulting",
    "Thermal Dynamics",
    "Industrial Solutions",
)


@dataclass
class _TenantState:
    tenant_id: str
    org_name: str
    industry_segment: str
    region: str
    employee_band: str
    account_executive_id: str
    created_at: datetime
    tier: str
    seats: int
    mrr_usd: float
    billing_cycle: str
    billing_day: int
    base_daily_events: float
    user_ids: list[str]
    churn_day: int | None = None
    decay_start_day: int | None = None
    plan_change_day: int | None = None
    plan_change_target: str | None = None
    is_churned: bool = False


class TelemetrySimulator:
    """Generates deterministic, partitioned B2B SaaS telemetry landing feeds.

    The simulator writes five interconnected feeds under ``config.output_dir``:
    - ``tenants/tenants.parquet``
    - ``subscription_events/dt=YYYY-MM-DD/part-000.parquet``
    - ``telemetry_events/dt=YYYY-MM-DD/part-000.parquet``
    - ``support_tickets/dt=YYYY-MM-DD/part-000.parquet``
    - ``invoices/dt=YYYY-MM-DD/part-000.parquet``
    plus an auditable ``manifest.json``.
    """

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self.profile: SimulationProfile = get_profile(config.profile)
        self.rng = np.random.default_rng(config.seed)
        self._event_seq = 0
        self._sub_seq = 0
        self._ticket_seq = 0
        self._invoice_seq = 0

    def _next_id(self, prefix: str, counter_attr: str) -> str:
        val: int = getattr(self, counter_attr) + 1
        setattr(self, counter_attr, val)
        return f"{prefix}_{val:08d}"

    def run(self) -> SimulationManifest:
        """Execute the full simulation and write landing partitions + manifest."""
        out_dir = self.config.output_dir
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        drift_start_day = (
            max(3, int(self.config.num_days * self.profile.drift_start_fraction))
            if self.profile.enable_drift
            else None
        )
        schema_evo_day = (
            max(3, int(self.config.num_days * self.profile.schema_evolution_fraction))
            if self.profile.enable_schema_evolution
            else None
        )

        tenants = self._initialize_tenants(drift_start_day=drift_start_day)
        tenants_df = self._write_tenants(tenants, out_dir)

        ledger = FaultLedger()
        late_queue: dict[int, list[dict[str, Any]]] = {}

        sub_rows_total = 0
        sub_parts = 0
        tel_rows_total = 0
        tel_parts = 0
        tkt_rows_total = 0
        tkt_parts = 0
        inv_rows_total = 0
        inv_parts = 0

        tel_columns: list[str] = []
        sub_columns: list[str] = []
        tkt_columns: list[str] = []
        inv_columns: list[str] = []

        for day_idx in range(self.config.num_days):
            current_date = self.config.start_date + timedelta(days=day_idx)
            in_drift = drift_start_day is not None and day_idx >= drift_start_day
            with_schema_evo = schema_evo_day is not None and day_idx >= schema_evo_day

            sub_batch = self._simulate_subscriptions_day(tenants, day_idx, current_date)
            if sub_batch:
                df_sub = pl.DataFrame(sub_batch)
                self._write_partition(df_sub, out_dir / "subscription_events", current_date)
                sub_rows_total += df_sub.height
                sub_parts += 1
                sub_columns = df_sub.columns

            tel_batch = self._simulate_telemetry_day(
                tenants=tenants,
                day_idx=day_idx,
                current_date=current_date,
                in_drift=in_drift,
                with_schema_evo=with_schema_evo,
                late_queue=late_queue,
                ledger=ledger,
            )
            if tel_batch:
                df_tel = pl.DataFrame(tel_batch)
                self._write_partition(df_tel, out_dir / "telemetry_events", current_date)
                tel_rows_total += df_tel.height
                tel_parts += 1
                tel_columns = df_tel.columns

            tkt_batch = self._simulate_tickets_day(
                tenants=tenants,
                day_idx=day_idx,
                current_date=current_date,
                in_drift=in_drift,
            )
            if tkt_batch:
                df_tkt = pl.DataFrame(tkt_batch)
                self._write_partition(df_tkt, out_dir / "support_tickets", current_date)
                tkt_rows_total += df_tkt.height
                tkt_parts += 1
                tkt_columns = df_tkt.columns

            inv_batch = self._simulate_invoices_day(
                tenants=tenants,
                day_idx=day_idx,
                current_date=current_date,
            )
            if inv_batch:
                df_inv = pl.DataFrame(inv_batch)
                self._write_partition(df_inv, out_dir / "invoices", current_date)
                inv_rows_total += df_inv.height
                inv_parts += 1
                inv_columns = df_inv.columns

        churned_count = sum(1 for t in tenants if t.is_churned)
        end_date = self.config.start_date + timedelta(days=self.config.num_days - 1)

        manifest = SimulationManifest(
            seed=self.config.seed,
            profile=self.config.profile,
            start_date=self.config.start_date,
            end_date=end_date,
            num_days=self.config.num_days,
            num_tenants=len(tenants),
            churned_tenants=churned_count,
            churn_rate=round(churned_count / len(tenants), 4),
            drift_start_day=drift_start_day,
            schema_evolution_day=schema_evo_day,
            injected_faults=ledger,
            feeds={
                "tenants": FeedSummary(
                    rows=tenants_df.height,
                    partitions=1,
                    columns=tenants_df.columns,
                ),
                "subscription_events": FeedSummary(
                    rows=sub_rows_total,
                    partitions=sub_parts,
                    columns=sub_columns,
                ),
                "telemetry_events": FeedSummary(
                    rows=tel_rows_total,
                    partitions=tel_parts,
                    columns=tel_columns,
                ),
                "support_tickets": FeedSummary(
                    rows=tkt_rows_total,
                    partitions=tkt_parts,
                    columns=tkt_columns,
                ),
                "invoices": FeedSummary(
                    rows=inv_rows_total,
                    partitions=inv_parts,
                    columns=inv_columns,
                ),
            },
        )

        manifest_path = out_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest.model_dump(mode="json"), indent=2) + "\n",
            encoding="utf-8",
        )
        return manifest

    def _initialize_tenants(self, drift_start_day: int | None) -> list[_TenantState]:
        tier_names = ("starter", "growth", "enterprise")
        tier_probs = (0.45, 0.35, 0.20)
        ae_ids = [f"ae_{i:02d}" for i in range(1, 13)]

        tenants: list[_TenantState] = []
        min_churn_day = min(max(5, int(self.config.num_days * 0.25)), self.config.num_days - 1)

        for idx in range(1, self.config.num_tenants + 1):
            tenant_id = f"ten_{idx:05d}"
            tier = str(self.rng.choice(tier_names, p=tier_probs))
            tier_spec = PLAN_TIERS[tier]
            base_seats = int(tier_spec["base_seats"])
            seat_mult = float(self.rng.uniform(0.75, 1.45))
            seats = max(5, round(base_seats * seat_mult))
            mrr = round(seats * float(tier_spec["seat_price_usd"]), 2)

            prefix = str(self.rng.choice(ORG_PREFIXES))
            suffix = str(self.rng.choice(ORG_SUFFIXES))
            org_name = f"{prefix} {suffix} #{idx:03d}"

            created_days_ago = int(self.rng.integers(30, 540))
            created_dt = datetime.combine(
                self.config.start_date - timedelta(days=created_days_ago),
                datetime.min.time(),
                tzinfo=UTC,
            ) + timedelta(hours=int(self.rng.integers(8, 18)))

            base_daily = (
                float(tier_spec["base_daily_events"])
                * float(self.rng.lognormal(mean=0.0, sigma=0.35))
                * self.config.scale_events
            )
            num_users = max(3, min(seats, round(seats * float(self.rng.uniform(0.45, 0.90)))))
            user_ids = [f"usr_{idx:05d}_{u:03d}" for u in range(1, num_users + 1)]

            # Assign organic churn or drift-era churn
            churn_day: int | None = None
            decay_start_day: int | None = None
            if self.rng.random() < self.profile.base_churn_rate:
                churn_day = int(self.rng.integers(min_churn_day, self.config.num_days))
            elif (
                drift_start_day is not None
                and drift_start_day < self.config.num_days - 2
                and self.rng.random() < self.profile.drift_extra_churn_rate
            ):
                churn_day = int(self.rng.integers(drift_start_day + 1, self.config.num_days))

            if churn_day is not None:
                lead = int(self.rng.integers(min(5, churn_day), min(26, churn_day) + 1))
                decay_start_day = max(0, churn_day - lead)

            # Schedule realistic mid-window plan upgrades/downgrades for SCD Type 2 coverage
            plan_change_day: int | None = None
            plan_change_target: str | None = None
            if self.config.num_days >= 12 and self.rng.random() < 0.22:
                max_change_day = (
                    churn_day - 3 if churn_day is not None else self.config.num_days - 2
                )
                if max_change_day > 4:
                    plan_change_day = int(self.rng.integers(3, max_change_day))
                    if tier == "starter":
                        plan_change_target = "growth"
                    elif tier == "growth":
                        plan_change_target = str(
                            self.rng.choice(("enterprise", "starter"), p=(0.65, 0.35))
                        )
                    else:
                        plan_change_target = "growth"

            tenants.append(
                _TenantState(
                    tenant_id=tenant_id,
                    org_name=org_name,
                    industry_segment=str(self.rng.choice(INDUSTRY_SEGMENTS)),
                    region=str(self.rng.choice(REGIONS, p=(0.30, 0.25, 0.20, 0.15, 0.10))),
                    employee_band=str(self.rng.choice(EMPLOYEE_BANDS)),
                    account_executive_id=str(self.rng.choice(ae_ids)),
                    created_at=created_dt,
                    tier=tier,
                    seats=seats,
                    mrr_usd=mrr,
                    billing_cycle=str(self.rng.choice(("monthly", "annual"), p=(0.75, 0.25))),
                    billing_day=int(self.rng.integers(1, 29)),
                    base_daily_events=max(1.0, base_daily),
                    user_ids=user_ids,
                    churn_day=churn_day,
                    decay_start_day=decay_start_day,
                    plan_change_day=plan_change_day,
                    plan_change_target=plan_change_target,
                )
            )
        return tenants

    def _write_tenants(self, tenants: list[_TenantState], out_dir: Path) -> pl.DataFrame:
        rows = [
            {
                "tenant_id": t.tenant_id,
                "org_name": t.org_name,
                "industry_segment": t.industry_segment,
                "region": t.region,
                "employee_band": t.employee_band,
                "account_executive_id": t.account_executive_id,
                "created_at": t.created_at,
            }
            for t in tenants
        ]
        df = pl.DataFrame(rows)
        tenants_dir = out_dir / "tenants"
        tenants_dir.mkdir(parents=True, exist_ok=True)
        df.write_parquet(tenants_dir / "tenants.parquet")
        return df

    def _simulate_subscriptions_day(
        self,
        tenants: list[_TenantState],
        day_idx: int,
        current_date: date,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        base_ts = datetime.combine(current_date, datetime.min.time(), tzinfo=UTC)

        for t in tenants:
            if day_idx == 0:
                rows.append(
                    {
                        "event_id": self._next_id("sub", "_sub_seq"),
                        "tenant_id": t.tenant_id,
                        "event_ts": base_ts + timedelta(minutes=int(self.rng.integers(0, 60))),
                        "plan_tier": t.tier,
                        "contracted_seats": t.seats,
                        "mrr_usd": t.mrr_usd,
                        "billing_cycle": t.billing_cycle,
                        "event_type": "snapshot_active",
                    }
                )
                continue

            if t.is_churned:
                continue

            if t.plan_change_day == day_idx and t.plan_change_target is not None:
                old_tier = t.tier
                new_tier = t.plan_change_target
                spec = PLAN_TIERS[new_tier]
                new_seats = max(
                    5,
                    round(int(spec["base_seats"]) * float(self.rng.uniform(0.85, 1.35))),
                )
                new_mrr = round(new_seats * float(spec["seat_price_usd"]), 2)
                event_type = "upgraded" if new_mrr >= t.mrr_usd else "downgraded"
                t.tier = new_tier
                t.seats = new_seats
                t.mrr_usd = new_mrr
                if event_type == "upgraded" and old_tier != new_tier:
                    t.base_daily_events *= 1.25
                else:
                    t.base_daily_events *= 0.80

                rows.append(
                    {
                        "event_id": self._next_id("sub", "_sub_seq"),
                        "tenant_id": t.tenant_id,
                        "event_ts": base_ts + timedelta(hours=int(self.rng.integers(9, 18))),
                        "plan_tier": t.tier,
                        "contracted_seats": t.seats,
                        "mrr_usd": t.mrr_usd,
                        "billing_cycle": t.billing_cycle,
                        "event_type": event_type,
                    }
                )

            if t.churn_day == day_idx:
                t.is_churned = True
                rows.append(
                    {
                        "event_id": self._next_id("sub", "_sub_seq"),
                        "tenant_id": t.tenant_id,
                        "event_ts": base_ts + timedelta(hours=int(self.rng.integers(10, 20))),
                        "plan_tier": t.tier,
                        "contracted_seats": 0,
                        "mrr_usd": 0.0,
                        "billing_cycle": t.billing_cycle,
                        "event_type": "churned",
                    }
                )

        return rows

    def _decay_factor(self, tenant: _TenantState, day_idx: int) -> float:
        """Return activity multiplier in (0, 1] reflecting pre-churn engagement decay."""
        if tenant.decay_start_day is None or tenant.churn_day is None:
            return 1.0
        if day_idx < tenant.decay_start_day:
            return 1.0
        span = max(1, tenant.churn_day - tenant.decay_start_day)
        progress = min(1.0, (day_idx - tenant.decay_start_day) / span)
        # Smooth drop from 1.0 down to ~0.22 just before churn
        return float(max(0.18, 1.0 - 0.78 * (progress**1.35)))

    def _simulate_telemetry_day(
        self,
        tenants: list[_TenantState],
        day_idx: int,
        current_date: date,
        in_drift: bool,
        with_schema_evo: bool,
        late_queue: dict[int, list[dict[str, Any]]],
        ledger: FaultLedger,
    ) -> list[dict[str, Any]]:
        is_weekend = current_date.weekday() >= 5
        weekday_mult = 0.18 if is_weekend else 1.0
        base_ts = datetime.combine(current_date, datetime.min.time(), tzinfo=UTC)

        module_probs = (
            np.array([0.31, 0.25, 0.22, 0.08, 0.14])
            if in_drift
            else np.array([0.27, 0.23, 0.19, 0.17, 0.14])
        )
        latency_mult = self.profile.drift_latency_multiplier if in_drift else 1.0
        error_rate_base = 0.015 + (self.profile.drift_error_boost if in_drift else 0.0)

        rows: list[dict[str, Any]] = []

        for t in tenants:
            if t.is_churned:
                continue

            decay = self._decay_factor(t, day_idx)
            expected = t.base_daily_events * weekday_mult * decay
            n_events = int(self.rng.poisson(lam=max(0.1, expected)))
            if n_events == 0:
                continue

            # Shrinking active user pool as churn approaches
            active_pool_size = max(1, round(len(t.user_ids) * max(0.30, decay)))
            active_users = t.user_ids[:active_pool_size]

            modules = self.rng.choice(TELEMETRY_MODULES, size=n_events, p=module_probs)
            # Working-hours skewed timestamps (07:00 - 20:00 UTC)
            seconds_offset = np.clip(
                self.rng.normal(loc=13.5 * 3600, scale=3.2 * 3600, size=n_events),
                0,
                86_399,
            ).astype(int)

            # Latency rises slightly during pre-churn friction and strongly during drift
            friction_mult = 1.0 + (1.0 - decay) * 0.45
            durations = (
                self.rng.lognormal(mean=5.6, sigma=0.65, size=n_events)
                * latency_mult
                * friction_mult
            ).astype(int)
            compute_units = np.round(
                np.maximum(0.05, durations / 450.0 * self.rng.uniform(0.7, 1.4, size=n_events)),
                3,
            )

            err_prob = min(0.35, error_rate_base + (1.0 - decay) * 0.05)
            err_draws = self.rng.random(size=n_events)
            user_indices = self.rng.integers(0, len(active_users), size=n_events)
            client_choices = self.rng.choice(
                CLIENT_VERSIONS, size=n_events, p=(0.15, 0.35, 0.42, 0.08)
            )

            for i in range(n_events):
                mod = str(modules[i])
                actions = MODULE_ACTIONS[mod]
                action = actions[int(self.rng.integers(0, len(actions)))]
                if err_draws[i] < err_prob * 0.65:
                    status_code = 500
                elif err_draws[i] < err_prob:
                    status_code = 429
                else:
                    status_code = 200

                row: dict[str, Any] = {
                    "event_id": self._next_id("evt", "_event_seq"),
                    "tenant_id": t.tenant_id,
                    "user_id": active_users[int(user_indices[i])],
                    "event_ts": base_ts + timedelta(seconds=int(seconds_offset[i])),
                    "module": mod,
                    "action": action,
                    "duration_ms": int(max(10, durations[i])),
                    "compute_units": float(compute_units[i]),
                    "status_code": status_code,
                    "client_version": str(client_choices[i]),
                }
                if with_schema_evo:
                    row["edge_pop"] = str(self.rng.choice(EDGE_POPS))
                    row["gpu_accelerated"] = bool(
                        mod in ("grid_sim", "load_forecast") and self.rng.random() < 0.35
                    )
                rows.append(row)

        # Apply controlled, audited fault injection to today's fresh telemetry batch
        rows = self._inject_telemetry_faults(
            rows=rows,
            day_idx=day_idx,
            late_queue=late_queue,
            ledger=ledger,
        )

        # Drain any late-arriving rows scheduled to land in today's partition
        if day_idx in late_queue:
            late_rows = late_queue.pop(day_idx)
            for lr in late_rows:
                if with_schema_evo and "edge_pop" not in lr:
                    lr["edge_pop"] = str(self.rng.choice(EDGE_POPS))
                    lr["gpu_accelerated"] = False
            rows.extend(late_rows)
        return rows

    def _inject_telemetry_faults(
        self,
        rows: list[dict[str, Any]],
        day_idx: int,
        late_queue: dict[int, list[dict[str, Any]]],
        ledger: FaultLedger,
    ) -> list[dict[str, Any]]:
        if not rows:
            return rows

        n = len(rows)

        # 1. Hold back a fraction of events to arrive 3-7 days late in a future partition
        if self.profile.late_arrival_rate > 0 and day_idx + 3 < self.config.num_days:
            n_late = int(self.rng.binomial(n, self.profile.late_arrival_rate))
            if n_late > 0:
                late_indices = set(
                    int(i) for i in self.rng.choice(n, size=min(n_late, n), replace=False)
                )
                kept: list[dict[str, Any]] = []
                for idx, row in enumerate(rows):
                    if idx in late_indices:
                        delay = int(self.rng.integers(3, min(8, self.config.num_days - day_idx)))
                        late_queue.setdefault(day_idx + delay, []).append(row)
                        ledger.late_arriving_events += 1
                    else:
                        kept.append(row)
                rows = kept

        n = len(rows)
        if n == 0:
            return rows

        # 2. Inject exact duplicate rows (same event_id)
        n_dupes = int(self.rng.binomial(n, self.profile.duplicate_rate))
        if n_dupes > 0:
            dupe_indices = self.rng.choice(n, size=min(n_dupes, n), replace=False)
            for idx in dupe_indices:
                rows.append(dict(rows[int(idx)]))
                ledger.duplicate_telemetry_events += 1

        # 3. Inject corrupt negative durations
        n_neg = int(self.rng.binomial(n, self.profile.negative_duration_rate))
        if n_neg > 0:
            neg_indices = self.rng.choice(n, size=min(n_neg, n), replace=False)
            for idx in neg_indices:
                rows[int(idx)]["duration_ms"] = -abs(int(rows[int(idx)]["duration_ms"]))
                ledger.negative_durations += 1

        # 4. Inject null tenant_ids
        n_null = int(self.rng.binomial(n, self.profile.null_tenant_rate))
        if n_null > 0:
            null_indices = self.rng.choice(n, size=min(n_null, n), replace=False)
            for idx in null_indices:
                rows[int(idx)]["tenant_id"] = None
                ledger.null_tenant_ids += 1

        # 5. Inject orphan tenant_ids (missing from tenants dimension)
        n_orphan = int(self.rng.binomial(n, self.profile.orphan_tenant_rate))
        if n_orphan > 0:
            orphan_indices = self.rng.choice(n, size=min(n_orphan, n), replace=False)
            for idx in orphan_indices:
                if rows[int(idx)]["tenant_id"] is not None:
                    rows[int(idx)]["tenant_id"] = f"ten_orphan_{int(self.rng.integers(1000, 9999))}"
                    ledger.orphan_tenant_ids += 1

        return rows

    def _simulate_tickets_day(
        self,
        tenants: list[_TenantState],
        day_idx: int,
        current_date: date,
        in_drift: bool,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        base_ts = datetime.combine(current_date, datetime.min.time(), tzinfo=UTC)
        drift_mult = self.profile.drift_ticket_multiplier if in_drift else 1.0

        for t in tenants:
            if t.is_churned:
                continue

            decay = self._decay_factor(t, day_idx)
            in_decay = decay < 0.95
            base_rate = (
                0.035 if t.tier == "enterprise" else (0.022 if t.tier == "growth" else 0.012)
            )
            # Pre-churn tenants file significantly more support tickets
            rate = base_rate * drift_mult * (1.0 + (1.0 - decay) * 4.5)
            n_tickets = int(self.rng.poisson(lam=rate))
            if n_tickets == 0:
                continue

            for _ in range(n_tickets):
                created_at = base_ts + timedelta(seconds=int(self.rng.integers(25_200, 75_600)))
                if in_decay or in_drift:
                    severity = str(
                        self.rng.choice(("P1", "P2", "P3", "P4"), p=(0.24, 0.36, 0.28, 0.12))
                    )
                    cat_probs = (0.42, 0.20, 0.16, 0.08, 0.14)
                else:
                    severity = str(
                        self.rng.choice(("P1", "P2", "P3", "P4"), p=(0.05, 0.18, 0.45, 0.32))
                    )
                    cat_probs = (0.20, 0.25, 0.15, 0.15, 0.25)

                category = str(self.rng.choice(TICKET_CATEGORIES, p=cat_probs))
                resolve_hours = float(self.rng.lognormal(mean=2.8 if in_decay else 1.9, sigma=0.7))
                is_open = bool(self.rng.random() < (0.25 if in_decay else 0.06))
                resolved_at: datetime | None = (
                    None if is_open else created_at + timedelta(hours=round(resolve_hours, 2))
                )
                csat_mean = 2.3 if in_decay else 4.3
                csat_score: int | None = (
                    None
                    if resolved_at is None
                    else int(np.clip(round(float(self.rng.normal(csat_mean, 0.8))), 1, 5))
                )
                rows.append(
                    {
                        "ticket_id": self._next_id("tkt", "_ticket_seq"),
                        "tenant_id": t.tenant_id,
                        "created_at": created_at,
                        "resolved_at": resolved_at,
                        "severity": severity,
                        "category": category,
                        "csat_score": csat_score,
                        "is_escalated": bool(
                            severity in ("P1", "P2")
                            and self.rng.random() < (0.55 if in_decay else 0.15)
                        ),
                    }
                )
        return rows

    def _simulate_invoices_day(
        self,
        tenants: list[_TenantState],
        day_idx: int,
        current_date: date,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        base_ts = datetime.combine(current_date, datetime.min.time(), tzinfo=UTC)

        for t in tenants:
            if t.is_churned:
                continue
            if current_date.day != t.billing_day:
                continue

            decay = self._decay_factor(t, day_idx)
            in_decay = decay < 0.90
            issued_at = base_ts + timedelta(hours=6)
            due_at = issued_at + timedelta(days=14)
            amount_usd = round(t.mrr_usd * (12.0 if t.billing_cycle == "annual" else 1.0), 2)

            if in_decay:
                status = str(self.rng.choice(("paid", "past_due", "failed"), p=(0.45, 0.35, 0.20)))
            else:
                status = str(self.rng.choice(("paid", "past_due", "failed"), p=(0.93, 0.05, 0.02)))

            paid_at: datetime | None = (
                issued_at + timedelta(days=int(self.rng.integers(1, 13)))
                if status == "paid"
                else None
            )

            rows.append(
                {
                    "invoice_id": self._next_id("inv", "_invoice_seq"),
                    "tenant_id": t.tenant_id,
                    "issued_at": issued_at,
                    "due_at": due_at,
                    "paid_at": paid_at,
                    "amount_usd": amount_usd,
                    "payment_status": status,
                }
            )
        return rows

    @staticmethod
    def _write_partition(df: pl.DataFrame, feed_dir: Path, partition_date: date) -> None:
        part_dir = feed_dir / f"dt={partition_date.isoformat()}"
        part_dir.mkdir(parents=True, exist_ok=True)
        df.write_parquet(part_dir / "part-000.parquet")
