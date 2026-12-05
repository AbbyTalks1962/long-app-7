# Equity Screening Lab
Upload all files to the root of a new GitHub repository. In Codespaces run:

    pip install -r requirements.txt
    python prepare.py --limit 1000
    streamlit run app.py

No contact details or API key required. The collector uses JANalytics and yfinance only. It saves static CSV and Parquet files under data/. Commit those files after checking coverage and applicable redistribution terms. Deploy app.py on Streamlit Community Cloud.

The 1,000-company target is not guaranteed. Yahoo may throttle requests or provide limited annual history. Historical statements may be restated; a 180-day reporting lag is an estimate, not verified filing dates. Backtests use adjusted prices, annual equal weighting, and a covered-universe benchmark, not an investable index. Survivorship bias, currency and split alignment, missing returns and trading costs limit interpretation. Long return backtesting only; short screen is educational research. PMAN, PFD and F-score are not implemented. Data downloads and full UI have not been tested here. Do not treat results as current recommendations.
