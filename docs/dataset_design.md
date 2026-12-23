# Dataset Design

## 1. Overview

The Phase 0 dataset (`data/scenarios.json`, `dataset_version: "0.1.0-phase0"`) contains **10 underlying business tasks** expressed in **3 paired language variants** (`en`, `ta`, `tanglish`), yielding **30 total evaluation samples** (not 30 independent underlying tasks).

Every task shares the same `expected_tools`, `expected_arguments`, `expected_numbers`, `expected_strings`, and `expected_csv` ground truth across all three languages.

## 2. Schema (`src/tam_toolbench/dataset.py`)

- `BenchmarkDataset`: `dataset_version`, `simulated_today` (`"2026-12-01"`), `tasks`
- `BenchmarkTask`: `task_id`, `description`, `expected_tools`, `expected_arguments`, `expected_numbers`, `expected_strings`, `expected_csv`, `variants`
- `ScenarioVariant`: `scenario_id`, `task_id`, `language` (`"en" | "ta" | "tanglish"`), `instruction`, `review_status` (`"baseline" | "pending_native_review" | "reviewed"`), `reviewer_notes`
- `ExpectedCsv`: `filename`, `required_columns`, `expected_row_count`, `expected_values`

All 7 CSV-producing tasks (`T02`, `T03`, `T04`, `T06`, `T07`, `T08`, `T10`) contain complete row-level ground truth enforced by `tests/test_dataset.py::test_all_csv_scenarios_have_complete_ground_truth` (`len(expected_values) == expected_row_count * len(required_columns)`).

## 3. Task Inventory (`data/scenarios.json`)

| Task ID | Expected Tool Sequence | CSV Output | Description |
| :--- | :--- | :--- | :--- |
| `T01` | `["query_sales"]` | None | Identify highest-revenue product last month (no CSV export). |
| `T02` | `["query_sales", "export_csv"]` | `top_product_nov.csv` (1 row) | Find highest-revenue product last month and export CSV. |
| `T03` | `["query_sales", "export_csv"]` | `chennai_nov_sales.csv` (3 rows) | List November 2026 sales in Chennai sorted by revenue desc and export CSV. |
| `T04` | `["query_sales", "export_csv"]` | `nov_category_summary.csv` (5 rows) | Category-wise quantity and revenue summary for November 2026 exported to CSV. |
| `T05` | `["query_sales", "calculator"]` | None | Compute 18% GST amount on Filter Coffee Powder revenue in November 2026. |
| `T06` | `["query_sales", "calculator", "export_csv"]` | `coffee_growth.csv` (1 row) | Compute Oct-to-Nov revenue growth % for Filter Coffee Powder and export CSV. |
| `T07` | `["query_sales", "export_csv"]` | `lowest_qty_nov.csv` (3 rows) | Find 3 products with lowest total quantity sold in November 2026 and export CSV. |
| `T08` | `["query_sales", "calculator", "export_csv"]` | `beverages_share.csv` (1 row) | Compute Beverages share % of November 2026 total revenue and export CSV. |
| `T09` | `["query_sales", "calculator"]` | None | Compute 12% sales commission on total Madurai revenue across all months. |
| `T10` | `["query_sales", "export_csv"]` | `region_summary_all.csv` (4 rows) | Regional summary across all months exported to CSV. |

## 4. Synthetic Sales Database (`data/sales.db`)

`src/tam_toolbench/db.py` defines 20 deterministic synthetic rows in table `sales`:
- Columns: `sale_id`, `sale_date`, `product_name`, `category`, `region`, `quantity`, `unit_price`, `discount_pct`, `revenue`
- Date range: `2026-09-05` to `2026-11-28`
- Categories: `Beverages`, `Grains`, `Dairy`, `Spices`, `Oils`
- Regions: `Chennai`, `Coimbatore`, `Madurai`, `Trichy`
- `revenue` is computed deterministically as `round(quantity * unit_price * (1.0 - discount_pct / 100.0), 2)`.

## 5. Translation Review Status

- **English (`en`):** 10 variants — `review_status: "baseline"`.
- **Tamil (`ta`):** 10 variants — `review_status: "pending_native_review"`.
- **Tanglish (`tanglish`):** 10 variants — `review_status: "pending_native_review"`.

All 20 Tamil and Tanglish translations are **not yet validated by a native speaker**. A review sheet containing the English reference alongside each Tamil and Tanglish instruction is provided at `reports/diagnostic/translation_review.csv`.
