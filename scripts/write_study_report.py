"""Write bilingual study reports from saved final01 outputs."""
from pathlib import Path

from neurovision.provenance import read, rows, sha

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/real/final01"
OUT = RUN / "test"

def read_table(path):
    return rows(path)

def number(value, digits=2, scale=1):
    return "N/A" if value in ("", None) else f"{float(value)*scale:.{digits}f}"

def interval(row, metric="mean", digits=2, scale=1):
    return (number(row[metric], digits, scale) + " [" + number(row["ci_low"], digits, scale)
            + "–" + number(row["ci_high"], digits, scale) + "]")

def mdtable(headers, data):
    return ("| " + " | ".join(headers) + " |\n| " + " | ".join(["---"]*len(headers)) + " |\n"
            + "\n".join("| " + " | ".join(map(str, row)) + " |" for row in data))

def generate():
    check = read(OUT / "test_checks.json")
    assert check["metrics_sha256"] == sha(OUT / "metrics.csv") and check["cases"] == 72
    assert not check["synthetic"]
    freeze = read(RUN / "freeze.json")
    assert freeze["best"] == check["checkpoint_sha256"]
    val = {(r["region"],r["metric"]):r for r in rows(RUN/"val/summary.csv")}
    metrics = {(r["region"],r["metric"]):r for r in rows(OUT/"summary.csv")}
    sensitivity = {(r["cohort"],r["region"],r["metric"]):r for r in rows(OUT/"sensitivity/summary.csv")}
    agreement = {(r["region"],r["feature"]):r for r in rows(OUT/"agreement.csv")}
    counts = read(OUT/"sensitivity/counts.json")["all"]
    qc = rows(RUN/"val/registration_review.csv")
    test_qc = rows(OUT/"registration_checks.csv")
    assert len(qc)==73 and len(test_qc)==72
    assert all(r["status"]=="disabled" for r in rows(OUT/"atlas_qc.csv"))
    assert all(r["status"]=="disabled" for r in qc)
    nesting = rows(OUT/"sensitivity/nesting.csv")
    nest = {k:sum(int(r[k])>0 for r in nesting) for k in ("ET_outside_TC","TC_outside_WT")}
    test_features = rows(OUT/"features_long.csv")
    missing = sum(r["status"]!="ok" for r in test_features)
    status = counts["ET_reference_ml"]
    groups = [("all","Original test"),("A","A · near duplicates excluded"),
              ("B","B · possible repeats also excluded"),("C_posthoc","C · extra screen after freeze"),
              ("near_overlap","Near-overlap group")]
    regions = ("WT","TC","ET")
    enhead=["Region","Dice mean [95% CI]","Absolute error, mL [95% CI]","HD95, mm (n)","Precision","Recall"]
    ithead=["Regione","Dice medio [IC 95%]","Errore assoluto mL [IC 95%]","HD95 mm (n)","Precisione","Sensibilità"]
    regional=[]
    for k in regions:
        region_metrics = {key: metrics[k,key] for key in ("dice", "abs_error_ml", "hd95_mm", "precision", "recall")}
        regional.append([k,interval(region_metrics["dice"],digits=1,scale=100)+"%",
            interval(region_metrics["abs_error_ml"]),number(region_metrics["hd95_mm"]["mean"])+" ("+region_metrics["hd95_mm"]["n"]+")",
            number(region_metrics["precision"]["mean"],1,100)+"%",
            number(region_metrics["recall"]["mean"],1,100)+"%"])
    sens=[]
    for key,label in groups:
        d=sensitivity[key,"WT","dice"]
        v=sensitivity[key,"WT","abs_error_ml"]
        sens.append([label,d["total"],interval(d,digits=1,scale=100)+"%",interval(v),
                     number(sensitivity[key,"TC","dice"]["mean"],1,100)+"%",
                     number(sensitivity[key,"ET","dice"]["mean"],1,100)+"%"])
    rad=[]
    for region in ("WT","ET"):
        for feature in ("VoxelVolume","MeshVolume","SurfaceArea","Sphericity","Mean","Median",
                        "Variance","Entropy","Contrast","JointEntropy"):
            r=agreement[region,feature]
            rad.append([region,feature,r["n"],interval(r,metric="icc",digits=3),
                        number(r["mae"],3),number(r["bias"],3)])
    et=[]
    for key in ("absent","under_1","at_least_1"):
        s=status[key]
        et.append([key,s["n"],s["status"].get("present",0),s["status"].get("missed",0),
                   s["status"].get("false_positive",0),s["valid_dice"],
                   number(s["mean_dice"],1,100)+"%" if s["mean_dice"] is not None else "N/A"])
    md=[]
    enmd=["# NeuroVision · Scientific report\n",
          "Exploratory internal study on MSD Task01 BrainTumour. Results from final01.\n"]
    def heading(it,en):
        md.append("## "+it+"\n")
        enmd.append("## "+en+"\n")
    def para(it,en,warning=False):
        md.append(("> " if warning else "")+it+"\n")
        enmd.append(("> " if warning else "")+en+"\n")
    def table(ih,eh,values):
        md.append(mdtable(ih,values)+"\n")
        enmd.append(mdtable(eh,values)+"\n")
    md.extend(["# NeuroVision · Relazione scientifica\n",
               "Studio interno esplorativo su MSD Task01 BrainTumour. Ultimo aggiornamento dai risultati salvati di final01.\n"])
    para("Il confronto comprende 72 scansioni dello split originale. Il controllo delle immagini ha trovato forti somiglianze tra split. I risultati restano esplorativi e non dimostrano indipendenza a livello di paziente o utilità clinica.",
         "The 72-scan original split contains highly similar images across partitions. Results are exploratory. Patient independence and clinical utility remain unverified.",True)
    heading("Obiettivo e dati","Objective and data")
    para("La domanda riguarda l’effetto della sostituzione delle maschere di riferimento con predizioni automatiche sulle misure spaziali, volumetriche e radiomiche. Si usano le 484 scansioni annotate della porzione training pubblica di Task01. Lo split interno comprende 339 training, 73 validazione e 72 test. Gli ID delle scansioni sono stati usati come proxy dei pazienti. Non è stato utilizzato il test ufficiale non annotato del dataset.",
         "We compare automatic and reference masks for spatial, volume and radiomic measurements. The study uses 484 labelled scans from the public Task01 training release. The internal split contains 339 training, 73 validation and 72 test scans. Scan IDs serve as patient proxies. The official unlabelled challenge test set was not used.")
    heading("Metodo e congelamento","Methods and protocol freeze")
    para("Una U-Net 3D residua MONAI è stata addestrata da zero per 100 epoche su Kaggle con GPU Tesla T4. Il checkpoint dell’epoca 90 è stato scelto sulla validazione. Quattro sequenze FLAIR, T1, T1gd e T2 sono normalizzate per scansione. Inferenza locale FP32 su CPU con patch 128³, sovrapposizione 50%, fusione gaussiana e soglia >0,5. WT, TC ed ET sono predetti con canali indipendenti. Il protocollo e il checkpoint sono stati congelati prima dell’unica inferenza sui 72 casi.",
         "A residual MONAI 3D U-Net trained from scratch for 100 epochs on a Kaggle Tesla T4. Epoch 90 was selected using validation. FLAIR, T1, T1gd and T2 were normalised per scan. Local CPU FP32 inference used 128³ patches, 50% overlap, Gaussian blending and a threshold above 0.5. WT, TC and ET are independent output channels. The protocol and checkpoint were frozen before the single 72-scan inference.")
    para("WT comprende le etichette 1–3, TC le etichette 2–3 ed ET l’etichetta 3. Gli endpoint primari sono Dice WT ed errore assoluto WT in mL. Gli IC al 95% sono percentili di 1.000 ricampionamenti degli ID di scansione. Per due maschere vuote Dice è mancante. HD95 è definita solo quando entrambe sono presenti.",
         "WT covers labels 1–3, TC labels 2–3 and ET label 3. Primary endpoints are WT Dice and absolute WT volume error in mL. Confidence intervals use 1,000 bootstrap resamples of scan IDs. Dice is missing when both masks are empty. HD95 requires two nonempty masks.")
    heading("Risultati sui 72 casi","Results on 72 scans")
    table(ithead,enhead,regional)
    para("Per WT il Dice medio è "+interval(metrics["WT","dice"],digits=1,scale=100)+"%, con errore assoluto medio di "+interval(metrics["WT","abs_error_ml"])+" mL. In validazione il Dice WT era "+number(val["WT","dice"]["mean"],1,100)+"% e l’errore assoluto medio "+number(val["WT","abs_error_ml"]["mean"])+" mL. Il test mostra un calo descrittivo di "+number(float(val["WT","dice"]["mean"])-float(metrics["WT","dice"]["mean"]),2,100)+" punti percentuali e un aumento di "+number(float(metrics["WT","abs_error_ml"]["mean"])-float(val["WT","abs_error_ml"]["mean"]))+" mL. Il bias WT predizione meno riferimento è "+number(metrics["WT","delta_ml"]["mean"])+" mL.",
         "Mean WT Dice was "+number(metrics["WT","dice"]["mean"],1,100)+"%, with mean absolute error "+number(metrics["WT","abs_error_ml"]["mean"])+" mL. Validation WT Dice was "+number(val["WT","dice"]["mean"],1,100)+"% and mean absolute error "+number(val["WT","abs_error_ml"]["mean"])+" mL. These are descriptive differences. Mean signed WT bias was "+number(metrics["WT","delta_ml"]["mean"])+" mL.")
    para("Il Dice diminuisce da WT a TC ed ET. La media HD95 WT è "+number(metrics["WT","hd95_mm"]["mean"])+" mm e la mediana "+number(metrics["WT","hd95_mm"]["median"])+" mm. La distanza e l’errore volumetrico descrivono aspetti diversi della segmentazione. La media degli errori percentuali è sensibile ai riferimenti piccoli.",
         "Mean Dice decreases from WT to TC and ET. WT mean HD95 is "+number(metrics["WT","hd95_mm"]["mean"])+" mm and the median is "+number(metrics["WT","hd95_mm"]["median"])+" mm. Boundary distance and volume error describe different aspects of segmentation. Percentage errors can be strongly affected by small reference volumes.")
    heading("Distribuzioni delle metriche","Metric distributions")
    all_metrics=[]
    for region in regions:
        for key in ("dice","abs_error_ml","hd95_mm","precision","recall","delta_ml","error_pct"):
            r=metrics[region,key]
            all_metrics.append([region,key,r["n"]+"/"+r["total"],interval(r,digits=3),
                                number(r["median"],3),number(r["iqr"],3)])
    table(["Regione","Metrica","N validi","Media [IC 95%]","Mediana","IQR"],
          ["Region","Metric","Valid N","Mean [95% CI]","Median","IQR"],all_metrics)
    para("Dice, precisione e sensibilità sono rapporti tra 0 e 1. Le distanze HD95 sono in mm. Gli errori e i bias di volume sono in mL. error_pct è la differenza percentuale rispetto al riferimento positivo. Gli intervalli sono descrittivi per ID di scansione e risentono della dipendenza tra immagini.",
         "Dice, precision and recall are ratios between 0 and 1. HD95 is measured in mm. Volume errors and signed differences are in mL. error_pct is the percentage difference from positive reference volume. Intervals describe scan IDs and are affected by image dependence.")
    heading("Regioni piccole e coerenza","Small regions and nesting")
    table(["ET di riferimento","N","Entrambe presenti","Mancate","Falsi positivi","N Dice","Dice medio"],
          ["ET reference","N","Both present","Missed","False positives","N Dice","Mean Dice"],et)
    para("Nei tre casi senza ET di riferimento la predizione contiene ET. Per i casi sotto 1 mL la media Dice è bassa e il gruppo è piccolo. HD95 ET è disponibile per 69 casi. I canali indipendenti hanno voxel TC fuori da WT in "+str(nest["TC_outside_WT"])+" casi ed ET fuori da TC in "+str(nest["ET_outside_TC"])+" casi. Non è stata applicata una correzione gerarchica.",
         "All three scans with absent reference ET had predicted ET. The under-1-mL group is small and has low mean Dice. ET HD95 is available for 69 scans. Independent channels have TC voxels outside WT in "+str(nest["TC_outside_WT"])+" scans and ET outside TC in "+str(nest["ET_outside_TC"])+" scans. No hierarchy correction was applied.")
    heading("Sovrapposizioni e analisi di sensibilità","Image overlap and sensitivity analysis")
    para("Prima del test è stata osservata una somiglianza molto elevata tra immagini di split diversi. Il controllo confronta le quattro sequenze sul volume completo per coppie selezionate con un campionamento preliminare. La correlazione centrata ≥0,995 in almeno tre sequenze identifica quasi duplicati. Sono presenti 24 coppie training–test e 4 validazione–test in questa classe. I gruppi A e B sono stati fissati prima dell’inferenza. B collega anche coppie con almeno una sequenza ≥0,995 o due ≥0,90. C è un controllo supplementare dopo il congelamento basato sul supporto non nullo FLAIR. I gruppi escludono componenti collegate a training o validazione e conservano un ID per componente. Il controllo non identifica con certezza i pazienti.",
         "Before inference, highly similar images were found across partitions. Candidate pairs were screened on a fixed grid and compared across all voxels of four sequences. A centred cosine of at least 0.995 in three sequences flags near duplicates. There are 24 training–test and four validation–test pairs in this class. A and B were fixed before inference. B also links pairs with one sequence at least 0.995 or two at least 0.90. C adds a post-freeze FLAIR support screen. Groups exclude connected components touching training or validation and retain one ID per component. These checks cannot establish patient identity.")
    table(["Gruppo","N","Dice WT [IC 95%]","Errore WT mL [IC 95%]","Dice TC","Dice ET"],
          ["Group","N","WT Dice [95% CI]","WT error mL [95% CI]","TC Dice","ET Dice"],sens)
    para("Il gruppo delle 28 scansioni con sovrapposizione quasi duplicata mostra un Dice WT maggiore rispetto ai gruppi esclusi. La composizione dei gruppi può influenzare il confronto. Gli intervalli non incorporano tutta l’incertezza dovuta alla dipendenza tra scansioni. Nessun sottogruppo costituisce una validazione esterna.",
         "The 28 scans linked by near-duplicate screening have higher mean WT Dice than the reduced cohorts. Differences in cohort composition can affect this comparison. The intervals do not capture all uncertainty from dependent scans. No subgroup constitutes external validation.")
    heading("Radiomica appaiata","Paired radiomics")
    para("PyRadiomics ha estratto 10 misure per WT su FLAIR ed ET su T1gd usando immagini normalizzate per scansione, bin width 0,25 e griglia nativa. Sono state confrontate le coppie complete con ICC di accordo assoluto A,1, differenza media, errore assoluto e limiti di accordo. Le misure mancanti sono "+str(missing)+" su "+str(len(test_features))+" valori. Per ET alcune maschere sono assenti o troppo piccole. Il volume da conteggio voxel resta disponibile.",
         "PyRadiomics extracted 10 measurements for WT on FLAIR and ET on T1gd using scan-normalised intensities, bin width 0.25 and native grids. Complete pairs were compared with absolute-agreement ICC(A,1), mean difference, absolute error and limits of agreement. There are "+str(missing)+" missing values out of "+str(len(test_features))+". Some ET masks were absent or too small. Voxel-count volume remains available.")
    table(["Regione","Misura","N","ICC [IC 95%]","MAE","Bias"],
          ["Region","Feature","N","ICC [95% CI]","MAE","Bias"],rad)
    para("Il volume ha ICC "+number(agreement["WT","VoxelVolume"]["icc"],3)+" per WT e "+number(agreement["ET","VoxelVolume"]["icc"],3)+" per ET. La sfericità ha ICC "+number(agreement["WT","Sphericity"]["icc"],3)+" e "+number(agreement["ET","Sphericity"]["icc"],3)+". L’accordo dipende dalla variabilità del campione. Una buona concordanza volumetrica non garantisce contorni o misure di forma equivalenti.",
         "Voxel-volume ICC is "+number(agreement["WT","VoxelVolume"]["icc"],3)+" for WT and "+number(agreement["ET","VoxelVolume"]["icc"],3)+" for ET. Sphericity ICC is "+number(agreement["WT","Sphericity"]["icc"],3)+" and "+number(agreement["ET","Sphericity"]["icc"],3)+". Agreement depends on sample variability. High volume agreement does not guarantee equivalent boundaries or shape.")
    para("Per il volume voxel il bias WT è "+number(agreement["WT","VoxelVolume"]["bias"])+" mL e i limiti di accordo sono "+number(agreement["WT","VoxelVolume"]["loa_low"])+"–"+number(agreement["WT","VoxelVolume"]["loa_high"])+" mL. Per ET il bias è "+number(agreement["ET","VoxelVolume"]["bias"])+" mL e i limiti sono "+number(agreement["ET","VoxelVolume"]["loa_low"])+"–"+number(agreement["ET","VoxelVolume"]["loa_high"])+" mL. La tabella riporta MAE e bias nelle unità della singola misura. MeshVolume è in mm³, SurfaceArea in mm² e Sphericity è adimensionale.",
         "Voxel-volume WT bias is "+number(agreement["WT","VoxelVolume"]["bias"])+" mL, with limits of agreement "+number(agreement["WT","VoxelVolume"]["loa_low"])+" to "+number(agreement["WT","VoxelVolume"]["loa_high"])+" mL. ET bias is "+number(agreement["ET","VoxelVolume"]["bias"])+" mL, with limits "+number(agreement["ET","VoxelVolume"]["loa_low"])+" to "+number(agreement["ET","VoxelVolume"]["loa_high"])+" mL. MAE and bias use each feature's units. MeshVolume is in mm³, SurfaceArea in mm² and Sphericity is dimensionless.")
    heading("Registrazione anatomica","Anatomical registration")
    para("Sono state esaminate sei sezioni per ciascuna delle 73 registrazioni di validazione SRI24/LPBA40. Le trasformazioni rigide riproducono le mappe salvate e mantengono l’ordine dei 27 centroidi bilaterali. La revisione tecnica ha rilevato scarti locali e differenze di copertura. Mancano almeno tre coppie indipendenti di punti anatomici verificate entro 3 mm per caso. Tutte le 73 mappe di validazione e le 72 del test restano candidate. Nessuna stima lobare è stata approvata. Il controllo geometrico del test è automatico.",
         "Six slices were reviewed for each of the 73 SRI24/LPBA40 validation registrations. Rigid transforms reproduce the saved labels and preserve the order of 27 bilateral centroids. Technical review identified local discrepancies and differences in coverage. Three independent landmark pairs verified within 3 mm per case are unavailable. All 73 validation and 72 test maps remain candidates. No lobar estimates were approved. Test geometry checks were automated.")
    para("La mediana del Dice tra supporto T1 e supporto dell’atlante ricampionato è 0,939 in validazione e 0,937 nel test. La mediana dei voxel etichettati con T1 nullo è rispettivamente 6,67% e 6,09%. Il segnale nullo può includere aree interne e differenze di copertura. Queste misure geometriche non verificano la corrispondenza anatomica locale.",
         "Median nonzero T1 support Dice against the resampled template is 0.939 in validation and 0.937 in test. Median proportions of atlas labels with zero T1 signal are 6.67% and 6.09%. Zero signal can include internal areas and coverage differences. These geometric checks do not validate local anatomical correspondence.")
    heading("Limiti e conclusioni","Limitations and conclusions")
    para("Le sovrapposizioni tra immagini e l’assenza di identificativi affidabili impediscono una stima indipendente della generalizzazione. Le analisi di sensibilità riducono le corrispondenze rilevate senza escludere tutte le ripetizioni. I risultati supportano lo studio tecnico della segmentazione e della concordanza delle misure. Servono gruppi con identità verificate e una coorte esterna per una valutazione indipendente. Il lavoro non dimostra efficacia clinica.",
         "Image overlap and missing verified patient identifiers limit independent generalisation estimates. Sensitivity analyses reduce detected matches and may miss other repeats. The findings support technical study of segmentation and measurement agreement. Verified subject grouping and an external cohort are needed for independent evaluation. Clinical effectiveness has not been established.")
    heading("Visualizzazione di gruppo","Group visualisation")
    para("Le anteprime mostrano medie MRI e mappe aggregate delle predizioni e dei riferimenti salvati, ricampionate nello spazio SRI24. Per ogni gruppo le immagini sono mediate dopo normalizzazione per scansione, con supporto T1 in almeno metà del gruppo. Le mappe includono i voxel presenti in almeno il 10% del gruppo. Le differenze confrontano mappe di gruppo sogliate. Questa visualizzazione post-hoc usa registrazioni candidate senza approvazione indipendente dei punti anatomici e non dimostra localizzazioni cliniche. I singoli volumi restano privati.",
         "The rendered previews show mean MRI intensities and aggregated reference and prediction maps resampled to SRI24 space. Intensities are normalised per scan and averaged where T1 support covers at least half the group. Maps include voxels present in at least 10% of the group. Error layers compare thresholded group maps. This post-hoc visualisation uses candidate registrations without independent landmark approval. It cannot establish clinical localisation. Individual volumes remain private.")
    heading("Riproducibilità e fonti","Reproducibility and references")
    para("SHA-256 checkpoint "+freeze["best"]+". Le tabelle individuali, le predizioni, le tavole di revisione e i log restano nell’archivio locale privato. I risultati pubblici contengono solo aggregati.",
         "Checkpoint SHA-256 "+freeze["best"]+". Individual tables, predictions, review panels and logs remain in the private local archive. Public results contain aggregates only.")
    refs=[
      ("Antonelli et al. · The Medical Segmentation Decathlon (2022)","https://doi.org/10.1038/s41467-022-30695-9"),
      ("Maier-Hein et al. · Metrics Reloaded (2024)","https://doi.org/10.1038/s41592-023-02151-z"),
      ("van Griethuysen et al. · PyRadiomics (2017)","https://doi.org/10.1158/0008-5472.CAN-17-0339"),
      ("Koo and Li · Selecting and Reporting ICC (2016)","https://doi.org/10.1016/j.jcm.2016.02.012"),
      ("Rohlfing et al. · SRI24 (2010)","https://doi.org/10.1002/hbm.20906"),
      ("Shattuck et al. · LPBA40 (2008)","https://doi.org/10.1016/j.neuroimage.2007.09.031"),
      ("Medical Segmentation Decathlon","https://medicaldecathlon.com/"),
    ]
    for title,url in refs:
        md.append("- ["+title+"]("+url+")\n")
        enmd.append("- ["+title+"]("+url+")\n")
    report_dir = ROOT / "reports"
    report_dir.mkdir(exist_ok=True)
    (report_dir/"relazione_scientifica.md").write_text("\n".join(md),encoding="utf-8")
    (report_dir/"scientific_report.md").write_text("\n".join(enmd),encoding="utf-8")
    print("Wrote Italian and English reports")


if __name__=="__main__":
    generate()
