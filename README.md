# Nifty opening-gap tracker (runs online on GitHub, free)

Predicts the next Nifty open, saves each prediction, then scores it against the real open. Nothing runs on your computer, and it places no orders.

## Set up in the browser

1. Sign in at github.com and create a new **public** repository, for example `nifty-gap`.
2. Choose **Add file > Upload files**, add `gap_tracker.py` and `README.md`, and commit.
3. Choose **Add file > Create new file**. Type this exact name, including the folders and the first dot:
   `.github/workflows/nifty-gap.yml`
   Paste in everything from `nifty-gap.yml` and commit.
4. Open the **Actions** tab, choose **Nifty gap tracker > Run workflow**, keep `backtest`, and run it.
5. Open the finished run to read the backtest. After that, the schedule runs by itself.

If a run fails at "Save results" with a permission error, open **Settings > Actions > General > Workflow permissions** and choose **Read and write permissions**.

## What runs, Monday to Friday (IST)

| Time | Job |
|---|---|
| 08:45 | Predict today's open |
| About 09:35 | Score the predictions against the real open |
| 15:20 | Predict the next session's open |

`RESULTS.md` shows the accuracy so far. `predictions.csv` holds every prediction.

## Telegram alerts (optional)

Under **Settings > Secrets and variables > Actions**, add the secrets `TELEGRAM_TOKEN` and `TELEGRAM_CHAT_ID`. Never put the token in a file: the repository is public.

## Known limits

- GitHub can start a scheduled job late or, at busy times, skip it. The prediction jobs start 30 minutes early and wait. A late run still uses only prices up to 15:20 or 08:45, so the test stays honest.
- Data comes from Yahoo Finance through an unofficial library. It can be delayed or missing, and Yahoo may refuse some requests from GitHub.
- Results are scored with official Nifty prices from NSE's MCP service. If NSE is unavailable, Yahoo is used; the `price_source` column shows which.
- GIFT Nifty and FII/DII figures are not included.
- The US 10-year is tracked through note futures (`us10y_note`). That price falls when the yield rises.
- Don't change settings during the test period.
