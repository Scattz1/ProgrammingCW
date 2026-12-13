# Supermarket Basket Data Management and AI-Ready Analytics System

## Requirements

- Python 3.12 or newer
- Packages:

  ```
  pip install pandas matplotlib openpyxl
  ```

## Setup

Put these two files in the same folder:

```
supermarket_individual_ass.py
Supermarket_dataset_PAI.csv
```

## Running

```
python supermarket_individual_ass.py
```

On first run, the dataset is cleaned and loaded into `supermarket_basket.db` automatically. Then choose options from the menu by number (0 to exit).

| Command | Purpose |
|---|---|
| `python supermarket_individual_ass.py --test` | Run the unit tests |
| `python supermarket_individual_ass.py --data file.csv` | Use a different dataset |
| `python supermarket_individual_ass.py --init-config` | Create an editable `config.json` |

## Outputs

- `outputs/`: charts (PNG) and exported files (CSV / Excel)
- `activity.log`: log of user actions
- `supermarket_basket.db`: the SQLite database

## Troubleshooting

- **Missing module error:** run the `pip install` command above.
- **"no such column" error:** delete `supermarket_basket.db`, or choose menu option 1 to rebuild it.
