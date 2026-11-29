@echo off
chcp 65001 >nul
set PGBIN=D:\Users\HuajiMC\AppData\Local\Programs\anaconda\envs\dot-pg\Library\bin
set PGDATA_DIR=D:\dot-pgdata

if exist "%PGDATA_DIR%\postmaster.pid" (
    "%PGBIN%\pg_ctl.exe" -D "%PGDATA_DIR%" status >nul 2>&1
    if not errorlevel 1 (
        echo PostgreSQL is already running on port 5432.
        goto :check
    )
    del /q "%PGDATA_DIR%\postmaster.pid"
)

echo Starting PostgreSQL ...
"%PGBIN%\pg_ctl.exe" -D "%PGDATA_DIR%" -l "%PGDATA_DIR%\server.log" start

:check
timeout /t 2 >nul
"%PGBIN%\psql.exe" -h 127.0.0.1 -p 5432 -U dot -d dot -tAc "select 'PG ready, tables=' || count(*) from pg_tables where schemaname='public'"
echo.
echo This window can be closed. PostgreSQL keeps running.
pause
