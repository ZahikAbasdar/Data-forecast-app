@echo off
echo ================================================
echo  CleanCast - Event Cleaning Predictor
echo ================================================
echo.
echo Installing dependencies...
pip install -r requirements.txt
echo.
echo Starting Streamlit app...
echo Open your browser at: http://localhost:8501
echo.
python -m streamlit run app.py
pause
