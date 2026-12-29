# HPEC Paper - Low-Precision Small Transformers for Streaming Log Anomaly Detection

## Compile
  pdflatex main
  bibtex main
  pdflatex main
  pdflatex main

(or: latexmk -pdf main.tex)

## Filling in your results
All experimental numbers are macros defined at the top of main.tex (the FILL-IN DATA
MACROS block). Replace each \tbd{...} with your measured value. Anything left as \tbd
renders in RED in the PDF, so no placeholder can slip into a submission unnoticed.

Macro naming: \<Dataset><Precision><Metric>
  Dataset:   Hdfs | Bgl | Tbird
  Precision: Fp (FP32) | Mx (FP16/BF16) | In (INT8)
  Metric:    F=F1  P=Prec  R=Recall  Lo=p50  Hi=p99  Tp=throughput  Ram=peakRAM
Example: \renewcommand{\HdfsInF}{91.2}

Also fill: \Size{Fp,Mx,In}, \ParamFp, dataset split stats (\HdfsTpl etc),
and the headline numbers \HeadSpeedup \HeadMemCut \HeadFoneDelta used in the abstract.

## Pareto figure (Fig. 2)
Its points come from bare-number macros (*LatN = p50 latency ms, *FN = F1 %)
in the "PARETO PLOT COORDINATES" block near the top of main.tex. The defaults
are ILLUSTRATIVE (flagged in red in the caption); replace them with your
measured values and the frontier redraws automatically.
