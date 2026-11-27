# AI Deployment & Configuration Assistant

Phase 1 (Foundation): FastAPI backend with PostgreSQL connectivity.

## Setup (Windows PowerShell, from the project folder)

    py -3.12 -m venv .venv
    Set-ExecutionPolicy -Scope Process RemoteSigned
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt

## Database (run once)

    $psql = "C:\Program Files\PostgreSQL\18\bin\psql.exe"
    & $psql -U postgres -h localhost -c "CREATE ROLE ai_deploy_app LOGIN;"
    & $psql -U postgres -h localhost -c "\password ai_deploy_app"
    & $psql -U postgres -h localhost -c "CREATE DATABASE ai_deploy OWNER ai_deploy_app;"

## Configuration

    Copy-Item .env.example .env
    notepad .env      # set DB_PASSWORD; never share or commit this file

## Run and test

    python -m pytest
    python -m uvicorn app.main:app --reload

Open http://127.0.0.1:8000/docs, /health and /ready.
Leave the environment with `deactivate`.
