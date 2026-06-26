@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
echo ============================================================
echo  Pipeline HSI + AI (glukoza) - SVR (RBF)
echo ------------------------------------------------------------
echo  Na starcie pipeline zapyta o wariant:
echo    1) 500 sub-ROI                -^> wyniki_500subroi/
echo    2) 1000 sub-ROI               -^> wyniki_1000subroi/
echo    3) 500 sub-ROI + test leak    -^> wyniki_500subroi_testmix/
echo                                    (50 patchy z kazdego 2%%/6%%/14%% w treningu)
echo    4) 1500 sub-ROI               -^> wyniki_1500subroi/
echo    5) 2000 sub-ROI               -^> wyniki_2000subroi/
echo    6) 1000 sub-ROI + test leak   -^> wyniki_1000subroi_testmix/
echo                                    (100 patchy z kazdego 2%%/6%%/14%% w treningu)
echo    7) 1000 sub-ROI + test leak   -^> wyniki_1000subroi_testmix450/
echo                                    (150 patchy z kazdego 2%%/6%%/14%% w treningu)
echo    8) 1000 sub-ROI + test leak   -^> wyniki_1000subroi_testmix900/
echo                                    (300 patchy z kazdego 2%%/6%%/14%% w treningu)
echo    9) 1200 sub-ROI + test leak   -^> wyniki_1200subroi_testmix1200/
echo                                    (400 patchy z kazdego 2%%/6%%/14%% w treningu)
echo   10) 1200 sub-ROI + test leak   -^> wyniki_1200subroi_testmix1200_voting/
echo                                    (400 patchy z kazdego 2%%/6%%/14%% w treningu, Voting SVR+CNN)
echo ------------------------------------------------------------
echo  Uruchamiany model: MODEL 1 - SVR (Support Vector Regression, RBF)
echo  Pozostale modele (PLS, 1D-CNN, Voting) - WYLACZONE (zakomentowane)
echo  Grupy B/C/D (SelectKBest, Absorbancja, WaterPeak) - WYLACZONE
echo  (ustaw RUN_EXTRA_EXPERIMENTS=True w main.py aby wlaczyc)
echo ============================================================
echo.
cd /d "%~dp0"
"C:\Users\troll\AppData\Local\Programs\Python\Python313\python.exe" -u main.py
echo.
echo ============================================================
echo  Zakonczono. Nacisnij dowolny klawisz aby zamknac.
echo ============================================================
pause >nul
