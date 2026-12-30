# Architecture Decision Records

This directory captures key architectural trade-offs and design decisions for `feature-lakehouse`.

| ADR | Title | Status |
| :--- | :--- | :--- |
| [ADR-0001](./0001-lightweight-lakehouse-stack.md) | Local-First Lakehouse Compute & Storage Stack | Accepted |
| [ADR-0002](./0002-medallion-contracts-and-drift-guard.md) | Medallion Contracts, Quarantine Routing, SCD Type 2 & SQL View Drift Guard | Accepted |
| [ADR-0003](./0003-point-in-time-feature-store.md) | Leakage-Free Point-in-Time Feature Store & Delta Time-Travel Pinning | Accepted |
| [ADR-0004](./0004-online-feature-store-and-parity.md) | SQLite WAL Online Feature Store & Offline/Online Parity Verification | Accepted |
| [ADR-0005](./0005-temporal-ml-and-champion-registry.md) | Embargoed Temporal ML Training, Reason Codes & Delta Model Registry | Accepted |
