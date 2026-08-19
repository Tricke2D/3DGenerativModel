@echo off
echo ========================================
echo  3D Generative Shape Model - Demo
echo ========================================
echo.
echo 1. Generating new shapes...
echo.
set PYTHONPATH=C:\Users\dio.alif\PycharmProjects\GenerativeModel\3d-generative-shape-model\src
poetry run python scripts/demo.py --generate
echo.
echo 2. Starting web viewer...
echo.
echo    Open browser: http://localhost:8000
echo    Press Ctrl+C to stop
echo.
poetry run python scripts/demo.py --serve