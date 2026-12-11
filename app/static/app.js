"use strict";

/* ------------------------------------------------------------------ i18n */
const I18N = {
  en: {
    app_title: "Chest X-ray Pneumonia Assistant",
    app_sub: "AI decision support · research prototype",
    ruo: "Research use only · not for diagnosis",
    theme_toggle: "Toggle dark mode",
    github: "Source code",
    load_study: "Load study",
    drop_title: "Drop a chest X-ray here",
    drop_or: "or",
    browse: "browse files",
    drop_hint: "PNG, JPEG or DICOM · frontal view (PA/AP)",
    samples: "Sample studies",
    samples_hint: "Held-out test images with a known reference label",
    pediatric: "Pediatric",
    adult: "Adult",
    src_kermany: "Kermany test set",
    src_rsna: "RSNA test split",
    ref_pneumonia: "Reference: pneumonia",
    ref_normal: "Reference: normal",
    info: "Study information",
    info_file: "File",
    info_size: "Matrix",
    info_loaded: "Analysed",
    mode_original: "Original",
    mode_overlay: "Heatmap",
    mode_split: "Side by side",
    opacity: "Overlay",
    brightness: "Brightness",
    contrast: "Contrast",
    invert: "Invert",
    reset: "Reset",
    legend_low: "Lower",
    legend_high: "Higher contribution",
    legend_note: "Grad-CAM: regions that most increased the pneumonia score",
    tag_original: "Original",
    tag_overlay: "Grad-CAM",
    empty_title: "No study loaded",
    empty_text: "Upload a frontal chest X-ray or choose a sample study to start the analysis.",
    analysing: "Analysing…",
    findings: "AI findings",
    awaiting: "Awaiting a study",
    awaiting_text: "Results appear here after analysis.",
    pos_title: "Findings suggestive of pneumonia",
    pos_sub: "Probability is above the decision threshold.",
    neg_title: "No pneumonia detected",
    neg_sub: "Probability is below the decision threshold.",
    borderline: "Close to the decision threshold – interpret with caution.",
    prob_caption: "Calibrated probability of pneumonia",
    threshold: "Decision threshold",
    threshold_short: "Threshold",
    evidence: "Strongest evidence",
    reference: "Reference label",
    agrees: "agrees",
    disagrees: "disagrees",
    pneumonia: "Pneumonia",
    normal: "Normal",
    time: "Analysis time",
    side_right: "Right lung",
    side_left: "Left lung",
    zone_upper: "upper zone",
    zone_middle: "middle zone",
    zone_lower: "lower zone",
    evidence_note: "Patient's side, radiological convention (image left = patient's right). Approximate location of the strongest Grad-CAM activation.",
    copy: "Copy report",
    copied: "Copied",
    print: "Print",
    error_title: "Analysis failed",
    error_generic: "The server could not analyse this file.",
    perf: "Validated performance",
    perf_note: "Held-out test sets; threshold fixed before testing. Sensitivity is lower in adults, in patients aged 60+ and on PA views.",
    population: "Population",
    sens: "Sensitivity",
    spec: "Specificity",
    ped_long: "Pediatric (Kermany)",
    adult_long: "Adult (RSNA)",
    model: "Model",
    model_desc: "ConvNeXt-Tiny with ImageNet-22k pre-training, fine-tuned on 24,928 chest X-rays (Kermany pediatric + RSNA adult). Explanations: Grad-CAM.",
    model_version: "Version",
    disclaimer: "Not a medical device. This research prototype must not be used for diagnosis, triage or treatment decisions. Always rely on the assessment of a qualified clinician.",
    report_header: "AI-assisted chest X-ray analysis",
    report_result: "Result",
    report_prob: "Calibrated probability",
    report_model: "Model",
    report_perf: "Validated performance",
    footer: "Built by Emir Mutlu · MIT License",
    model_card: "Model card",
    privacy_note: "Runs entirely in your browser: images are never uploaded.",
    drop_hint_browser: "PNG or JPEG · frontal view (PA/AP)",
    model_loading: "Loading the AI model",
    model_ready: "AI model ready",
    model_failed: "The AI model could not be loaded. Please reload the page.",
    err_dicom: "DICOM files need the server version. Please use PNG or JPEG here.",
    err_decode: "Could not decode the image (PNG or JPEG expected).",
    // your hospital: site profiles
    site_title: "Your hospital",
    site_off_text: "The decision threshold was set at the two training hospitals and does not carry over to new ones. At four hospitals the model never saw, it caught 7 % (Vietnam), 18 % (Spain), 40 % (Stanford) and 34 % of children's and 50 % of adults' (Turkey) pneumonia cases. In simulations, a local threshold fitted on 500 of each hospital's own labelled X-rays raised this to about 90 %, at the cost of more false alarms (specificity 30–86 %). Check the model on your own X-rays and set a local threshold.",
    site_open: "Calibrate on your X-rays",
    site_removed: "{n} saved profiles were fitted for another model and have been removed.",
    site_removed_one: "A saved profile was fitted for another model and has been removed.",
    site_saved: "Saved profiles",
    site_use: "Use",
    site_badge: "Profile in use: {site}",
    site_switch: "Profile",
    site_threshold: "Local threshold",
    site_expected: "Expected sensitivity / specificity",
    site_ci: "95 % CI {sens} / {spec}",
    site_basis: "Fitted on",
    site_basis_value: "{n} X-rays ({pos} pneumonia) · {date}",
    site_details: "Details",
    site_turn_off: "Turn off",
    site_delete: "Delete",
    site_delete_confirm: "Delete the profile \"{site}\" from this browser? A downloaded copy is not affected.",
    site_add: "Add a profile for another X-ray machine",
    site_replace_confirm: "A profile named \"{site}\" is already saved in this browser. Replace it?",
    site_note: "Recalibrated for {site}, with its local threshold. Released model: {p} (threshold {t}).",
    prob_caption_site: "Probability recalibrated for your hospital",
    pos_sub_site: "Probability is above your hospital's local threshold.",
    neg_sub_site: "Probability is below your hospital's local threshold.",
    site_row: "{site} (local sample)",
    report_site: "Site profile",
    report_site_line: "{site}, local threshold {t}, fitted on {n} X-rays ({pos} pneumonia) on {date}; released model {p}",
    // calibration dialog
    close: "Close",
    calib_title: "Calibrate for your hospital",
    calib_sub: "Validate the model on your own labelled X-rays and set a local threshold",
    calib_lead: "Add frontal chest X-rays whose diagnosis you know, in two groups. The page measures how well the model separates them at your hospital, recalibrates its probabilities and picks the threshold for the sensitivity you choose: the same steps as pneumo calibrate. Results can differ between X-ray machines: if you have several, fit one profile per machine.",
    calib_pos: "Pneumonia",
    calib_pos_hint: "Confirmed pneumonia",
    calib_neg: "No pneumonia",
    calib_neg_hint: "Normal or other findings",
    calib_add: "Drop images or a folder, or click",
    calib_folder: "Choose a folder",
    calib_clear: "Clear",
    calib_none: "None yet",
    calib_count: "{n} X-rays",
    calib_count_one: "1 X-ray",
    calib_skipped: "{n} files skipped: not PNG or JPEG, or already added.",
    calib_skipped_one: "1 file skipped: not PNG or JPEG, or already added.",
    calib_skipped_dicom: "{n} DICOM files skipped: the browser reads PNG and JPEG only (or run pneumo calibrate).",
    calib_skipped_dicom_one: "1 DICOM file skipped: the browser reads PNG and JPEG only (or run pneumo calibrate).",
    calib_site: "Profile name (hospital, X-ray machine)",
    calib_site_default: "my-hospital",
    calib_site_ph: "e.g. City Hospital, room 2",
    calib_target: "Operating point",
    target_95: "Sensitivity 95 %",
    target_90: "Sensitivity 90 % (triage)",
    target_85: "Sensitivity 85 %",
    target_80: "Sensitivity 80 %",
    target_youden: "Balanced (Youden's J)",
    calib_prev: "Pneumonia share at your hospital (%)",
    calib_optional: "optional",
    calib_prev_ph: "e.g. 3",
    calib_prev_hint: "Only if you collected the pneumonia cases separately (an enriched sample): probabilities, PPV and NPV are then corrected to your hospital's share. Leave it empty for consecutive X-rays.",
    calib_need_start: "Add at least 2 X-rays to each group to start.",
    calib_need: "To pin the sensitivity down to about ±10 points at this operating point, add at least {need} pneumonia cases ({pos} so far) and at least {min} without pneumonia ({neg} so far), ideally a few hundred.",
    calib_need_ok: "{pos} pneumonia cases and {neg} without: enough to pin the sensitivity down to about ±10 points at this operating point (it needs {need}).",
    calib_privacy: "Runs entirely in this browser: no image or result leaves your device.",
    calib_import: "Import a profile",
    calib_run: "Run validation",
    calib_cancel: "Cancel",
    calib_loading_model: "Waiting for the AI model to load…",
    calib_scoring: "Analysing X-ray {i} of {n}",
    calib_eta: "about {t} left",
    calib_unreadable: "{n} could not be read and will be left out",
    calib_err_classes: "Each group needs at least 2 readable X-rays.",
    calib_err_import: "Could not import the profile: {msg}.",
    calib_err_json: "the file is not valid JSON",
    calib_err_fields: "the file is not a site profile",
    calib_err_model: "This profile was fitted for another model ({name}) and cannot be used with this one.",
    calib_err_prev: "Enter your hospital's pneumonia share as a percentage between 0.1 and 99, or leave the field empty.",
    calib_err_failed: "Validation failed: {msg}",
    res_auroc: "AUROC at your hospital",
    res_ci: "95 % CI {lo}–{hi}",
    res_n_sub: "X-rays · {p} pneumonia ({prev})",
    res_n_sub_enriched: "X-rays · {p} pneumonia ({prev} of this sample, {site} at your hospital)",
    res_thr_sub: "Local threshold · {target}",
    col_released: "Released threshold",
    col_local: "Local threshold",
    row_sens: "Sensitivity",
    row_spec: "Specificity",
    row_ppv: "Positive predictive value",
    row_npv: "Negative predictive value",
    row_ece: "Calibration error (ECE)",
    row_at_site: "at {site} prevalence",
    res_ci_short: "95 % CI {range}",
    res_local_note: "Local column: the saved threshold counted on your X-rays. The 95 % CIs show where its sensitivity and specificity at your hospital are likely to lie; the fewer the cases, the wider they are. Calibration error: fitted on one half of the X-rays, measured on the other.",
    res_heldout: "Local column: fitted on one half of your X-rays and measured on the other (a profile from an earlier version, without confidence intervals).",
    res_takeaway: "On your X-rays the released threshold finds {before} of the pneumonia cases and the local threshold {after}, at a specificity of {spec}. At your hospital, expect the local threshold to find between {lo} and {hi} of them (95 % CI).",
    res_takeaway_est: "Here the released threshold finds {before} of pneumonia cases. The local threshold is expected to find {after}, at a specificity of {spec}.",
    res_low_auroc: "AUROC below 0.70: the model hardly separates pneumonia from other X-rays here. A threshold cannot fix that; do not use the model at this hospital.",
    res_few_pos: "Only {pos} pneumonia cases: the sensitivity this threshold reaches at your hospital is very uncertain. Pinning it down to about ±10 points takes at least {need} cases: about {consecutive} consecutive X-rays at this prevalence, or collect pneumonia cases separately and enter your hospital's pneumonia share.",
    res_few_pos_enriched: "Only {pos} pneumonia cases: the sensitivity this threshold reaches at your hospital is very uncertain. Add {more} more confirmed cases ({need} in all) to pin it down to about ±10 points.",
    res_few_neg: "Only {neg} X-rays without pneumonia: the specificity is very uncertain. Add at least {min}, ideally several hundred.",
    res_enriched: "Enriched sample: probabilities, PPV, NPV and the calibration error are corrected to your hospital's pneumonia share of {site} (this sample has {prev}). Sensitivity, specificity, the AUROC and every decision do not depend on the share.",
    res_unreadable: "{n} files could not be read and were left out.",
    res_unreadable_one: "1 file could not be read and was left out.",
    res_no_curve: "The ROC curve is drawn right after a validation run; imported and saved profiles keep only the summary.",
    res_tech: "Technical details",
    res_platt: "Platt recalibration",
    res_local_thr: "Local threshold",
    res_target: "Operating point",
    res_prev_shift: "Pneumonia share: sample → hospital",
    res_shift: "Intercept and threshold shift (logit)",
    res_model: "Fitted for model",
    res_created: "Created",
    res_cli: "The downloaded profile also works outside the browser:",
    res_study: "This is the minimum check before a prospective clinical study, not a substitute for one.",
    res_restart: "Start over",
    res_download: "Download profile",
    res_apply: "Use in this browser",
    res_in_use: "In use",
    roc_curve: "ROC curve on your X-rays",
    roc_local: "Local threshold",
    roc_ci: "Bars: 95 % CI",
    roc_x: "1 − specificity",
    roc_y: "Sensitivity",
    roc_aria: "ROC curve on your X-rays, AUROC {auroc}. Released threshold: sensitivity {s1}, specificity {sp1}. Local threshold: sensitivity {s2}, specificity {sp2}. Use the arrow keys to move along the curve.",
  },
  tr: {
    app_title: "Göğüs Röntgeni Pnömoni Asistanı",
    app_sub: "Yapay zekâ karar desteği · araştırma prototipi",
    ruo: "Yalnızca araştırma amaçlı · tanı için kullanılamaz",
    theme_toggle: "Koyu modu aç/kapat",
    github: "Kaynak kod",
    load_study: "Çalışma yükle",
    drop_title: "Göğüs röntgenini buraya sürükleyin",
    drop_or: "veya",
    browse: "dosya seçin",
    drop_hint: "PNG, JPEG veya DICOM · ön görünüm (PA/AP)",
    samples: "Örnek çalışmalar",
    samples_hint: "Referans etiketi bilinen bağımsız test görüntüleri",
    pediatric: "Pediatrik",
    adult: "Erişkin",
    src_kermany: "Kermany test seti",
    src_rsna: "RSNA test bölümü",
    ref_pneumonia: "Referans: pnömoni",
    ref_normal: "Referans: normal",
    info: "Çalışma bilgileri",
    info_file: "Dosya",
    info_size: "Matris",
    info_loaded: "Analiz",
    mode_original: "Orijinal",
    mode_overlay: "Isı haritası",
    mode_split: "Yan yana",
    opacity: "Katman",
    brightness: "Parlaklık",
    contrast: "Kontrast",
    invert: "Negatif",
    reset: "Sıfırla",
    legend_low: "Düşük",
    legend_high: "Yüksek katkı",
    legend_note: "Grad-CAM: pnömoni skorunu en çok artıran bölgeler",
    tag_original: "Orijinal",
    tag_overlay: "Grad-CAM",
    empty_title: "Çalışma yüklenmedi",
    empty_text: "Analizi başlatmak için bir ön göğüs röntgeni yükleyin veya örnek bir çalışma seçin.",
    analysing: "Analiz ediliyor…",
    findings: "Yapay zekâ bulguları",
    awaiting: "Çalışma bekleniyor",
    awaiting_text: "Sonuçlar analizden sonra burada görünür.",
    pos_title: "Pnömoni ile uyumlu bulgular",
    pos_sub: "Olasılık karar eşiğinin üzerinde.",
    neg_title: "Pnömoni saptanmadı",
    neg_sub: "Olasılık karar eşiğinin altında.",
    borderline: "Karar eşiğine yakın – dikkatle yorumlayın.",
    prob_caption: "Kalibre edilmiş pnömoni olasılığı",
    threshold: "Karar eşiği",
    threshold_short: "Eşik",
    evidence: "En güçlü bulgu bölgesi",
    reference: "Referans etiket",
    agrees: "uyumlu",
    disagrees: "uyumsuz",
    pneumonia: "Pnömoni",
    normal: "Normal",
    time: "Analiz süresi",
    side_right: "Sağ akciğer",
    side_left: "Sol akciğer",
    zone_upper: "üst zon",
    zone_middle: "orta zon",
    zone_lower: "alt zon",
    evidence_note: "Hastanın tarafı, radyolojik konvansiyon (görüntünün solu = hastanın sağı). En güçlü Grad-CAM aktivasyonunun yaklaşık konumu.",
    copy: "Raporu kopyala",
    copied: "Kopyalandı",
    print: "Yazdır",
    error_title: "Analiz başarısız",
    error_generic: "Sunucu bu dosyayı analiz edemedi.",
    perf: "Doğrulanmış performans",
    perf_note: "Bağımsız test setleri; eşik testten önce sabitlendi. Duyarlılık erişkinlerde, 60 yaş üstünde ve PA çekimlerde daha düşüktür.",
    population: "Popülasyon",
    sens: "Duyarlılık",
    spec: "Özgüllük",
    ped_long: "Pediatrik (Kermany)",
    adult_long: "Erişkin (RSNA)",
    model: "Model",
    model_desc: "ImageNet-22k ön eğitimli ConvNeXt-Tiny, 24.928 göğüs röntgeniyle ince ayar (Kermany pediatrik + RSNA erişkin). Açıklama: Grad-CAM.",
    model_version: "Sürüm",
    disclaimer: "Tıbbi cihaz değildir. Bu araştırma prototipi tanı, triyaj veya tedavi kararlarında kullanılamaz. Her zaman yetkin bir hekimin değerlendirmesine başvurun.",
    report_header: "Yapay zekâ destekli göğüs röntgeni analizi",
    report_result: "Sonuç",
    report_prob: "Kalibre edilmiş olasılık",
    report_model: "Model",
    report_perf: "Doğrulanmış performans",
    footer: "Geliştiren: Emir Mutlu · MIT Lisansı",
    model_card: "Model kartı",
    privacy_note: "Tamamen tarayıcınızda çalışır: görüntüler hiçbir sunucuya yüklenmez.",
    drop_hint_browser: "PNG veya JPEG · ön görünüm (PA/AP)",
    model_loading: "Yapay zekâ modeli yükleniyor",
    model_ready: "Yapay zekâ modeli hazır",
    model_failed: "Yapay zekâ modeli yüklenemedi. Lütfen sayfayı yenileyin.",
    err_dicom: "DICOM dosyaları yalnızca sunucu sürümünde desteklenir. Lütfen PNG veya JPEG kullanın.",
    err_decode: "Görüntü okunamadı (PNG veya JPEG bekleniyor).",
    site_title: "Hastaneniz",
    site_off_text: "Karar eşiği, modelin eğitildiği iki hastanede belirlendi ve yeni hastanelerde aynı şekilde çalışmıyor. Modelin hiç görmediği dört hastanede bu eşik pnömoni vakalarının %7'sini (Vietnam), %18'ini (İspanya), %40'ını (Stanford), Türkiye'de ise çocuklarda %34'ünü, yetişkinlerde %50'sini yakaladı. Simülasyonlarda, her hastanenin kendi etiketli 500 röntgeniyle belirlenen yerel bir eşik bu oranı yaklaşık %90'a çıkardı; bedeli daha fazla yanlış alarm oldu (özgüllük %30–86). Modeli kendi röntgenlerinizle sınayın ve yerel bir eşik belirleyin.",
    site_open: "Kendi röntgenlerinizle kalibre edin",
    site_removed: "Kayıtlı {n} profil başka bir model için hazırlanmıştı ve kaldırıldı.",
    site_removed_one: "Kayıtlı bir profil başka bir model için hazırlanmıştı ve kaldırıldı.",
    site_saved: "Kayıtlı profiller",
    site_use: "Kullan",
    site_badge: "Kullanılan profil: {site}",
    site_switch: "Profil",
    site_threshold: "Yerel eşik",
    site_expected: "Beklenen duyarlılık / özgüllük",
    site_ci: "%95 GA {sens} / {spec}",
    site_basis: "Dayanak",
    site_basis_value: "{n} röntgen ({pos} pnömoni) · {date}",
    site_details: "Ayrıntılar",
    site_turn_off: "Kapat",
    site_delete: "Sil",
    site_delete_confirm: "\"{site}\" profili bu tarayıcıdan silinsin mi? İndirdiğiniz kopya etkilenmez.",
    site_add: "Başka bir röntgen cihazı için profil ekleyin",
    site_replace_confirm: "Bu tarayıcıda \"{site}\" adlı bir profil zaten kayıtlı. Yenisiyle değiştirilsin mi?",
    site_note: "{site} için yerel eşikle yeniden kalibre edildi. Yayınlanan model: {p} (eşik {t}).",
    prob_caption_site: "Hastaneniz için yeniden kalibre edilmiş olasılık",
    pos_sub_site: "Olasılık hastanenizin yerel eşiğinin üzerinde.",
    neg_sub_site: "Olasılık hastanenizin yerel eşiğinin altında.",
    site_row: "{site} (yerel örnek)",
    report_site: "Hastane profili",
    report_site_line: "{site}, yerel eşik {t}, {date} tarihinde {n} röntgenle ({pos} pnömoni) hazırlandı; yayınlanan model {p}",
    close: "Kapat",
    calib_title: "Hastanenize göre kalibre edin",
    calib_sub: "Modeli kendi etiketli röntgenlerinizle doğrulayın ve yerel bir eşik belirleyin",
    calib_lead: "Tanısını bildiğiniz ön göğüs röntgenlerini iki grup halinde ekleyin. Sayfa, modelin bunları hastanenizde ne kadar iyi ayırdığını ölçer, olasılıkları yeniden kalibre eder ve seçtiğiniz duyarlılık için eşiği belirler: pneumo calibrate ile aynı adımlar. Sonuçlar röntgen cihazına göre değişebilir: birden fazla cihazınız varsa her biri için ayrı bir profil hazırlayın.",
    calib_pos: "Pnömoni",
    calib_pos_hint: "Doğrulanmış pnömoni",
    calib_neg: "Pnömoni yok",
    calib_neg_hint: "Normal veya başka bulgular",
    calib_add: "Görüntü veya klasör sürükleyin ya da tıklayın",
    calib_folder: "Klasör seçin",
    calib_clear: "Temizle",
    calib_none: "Henüz yok",
    calib_count: "{n} röntgen",
    calib_count_one: "1 röntgen",
    calib_skipped: "{n} dosya atlandı: PNG/JPEG değil veya zaten eklenmiş.",
    calib_skipped_dicom: "{n} DICOM dosyası atlandı: tarayıcı yalnızca PNG ve JPEG okur (ya da pneumo calibrate kullanın).",
    calib_site: "Profil adı (hastane, röntgen cihazı)",
    calib_site_default: "hastanem",
    calib_site_ph: "ör. Şehir Hastanesi, 2. oda",
    calib_target: "Çalışma noktası",
    target_95: "Duyarlılık %95",
    target_90: "Duyarlılık %90 (triyaj)",
    target_85: "Duyarlılık %85",
    target_80: "Duyarlılık %80",
    target_youden: "Dengeli (Youden J)",
    calib_prev: "Hastanenizdeki pnömoni oranı (%)",
    calib_optional: "isteğe bağlı",
    calib_prev_ph: "ör. 3",
    calib_prev_hint: "Yalnızca pnömoni vakalarını ayrıca topladıysanız (zenginleştirilmiş örnek): olasılıklar, PPV ve NPV hastanenizdeki orana göre düzeltilir. Ardışık röntgenler için boş bırakın.",
    calib_need_start: "Başlamak için her gruba en az 2 röntgen ekleyin.",
    calib_need: "Bu çalışma noktasında duyarlılığı yaklaşık ±10 yüzde puanlık bir güven aralığıyla belirlemek için en az {need} pnömoni vakası (şu an {pos}) ve pnömonisi olmayan en az {min} röntgen (şu an {neg}; ideal olarak birkaç yüz) ekleyin.",
    calib_need_ok: "{pos} pnömoni vakası ve pnömonisi olmayan {neg} röntgen: bu çalışma noktasında duyarlılığı yaklaşık ±10 yüzde puanlık bir güven aralığıyla belirlemeye yeter (en az {need} vaka gerekir).",
    calib_privacy: "Tamamen bu tarayıcıda çalışır: hiçbir görüntü veya sonuç cihazınızdan çıkmaz.",
    calib_import: "Profil içe aktar",
    calib_run: "Doğrulamayı başlat",
    calib_cancel: "İptal",
    calib_loading_model: "Yapay zekâ modelinin yüklenmesi bekleniyor…",
    calib_scoring: "{n} röntgenden {i}. analiz ediliyor",
    calib_eta: "yaklaşık {t} kaldı",
    calib_unreadable: "{n} dosya okunamadı ve dışarıda bırakılacak",
    calib_err_classes: "Her grupta okunabilir en az 2 röntgen olmalı.",
    calib_err_import: "Profil içe aktarılamadı: {msg}.",
    calib_err_json: "dosya geçerli bir JSON değil",
    calib_err_fields: "dosya bir hastane profili değil",
    calib_err_model: "Bu profil başka bir model ({name}) için hazırlanmış; bu modelle kullanılamaz.",
    calib_err_prev: "Hastanenizdeki pnömoni oranını 0,1 ile 99 arasında bir yüzde olarak girin ya da alanı boş bırakın.",
    calib_err_failed: "Doğrulama başarısız: {msg}",
    res_auroc: "Hastanenizdeki AUROC",
    res_ci: "%95 GA {lo}–{hi}",
    res_n_sub: "röntgen · {p} pnömoni ({prev})",
    res_n_sub_enriched: "röntgen · {p} pnömoni (bu örnekte {prev}, hastanenizde {site})",
    res_thr_sub: "Yerel eşik · {target}",
    col_released: "Yayınlanan eşik",
    col_local: "Yerel eşik",
    row_sens: "Duyarlılık",
    row_spec: "Özgüllük",
    row_ppv: "Pozitif prediktif değer",
    row_npv: "Negatif prediktif değer",
    row_ece: "Kalibrasyon hatası (ECE)",
    row_at_site: "{site} yaygınlıkta",
    res_ci_short: "%95 GA {range}",
    res_local_note: "Yerel sütun: kaydedilen eşik, röntgenlerinizde sayıldı. %95 güven aralıkları, bu eşiğin hastanenizdeki duyarlılık ve özgüllüğünün büyük olasılıkla nerede olduğunu gösterir; vaka sayısı azaldıkça aralıklar genişler. Kalibrasyon hatası: röntgenlerin bir yarısında kurulup diğer yarısında ölçüldü.",
    res_heldout: "Yerel sütun: röntgenlerinizin bir yarısında kuruldu, diğer yarısında ölçüldü (önceki bir sürümün profili, güven aralıkları yok).",
    res_takeaway: "Röntgenlerinizde yayınlanan eşik pnömoni vakalarının {before} kadarını, yerel eşik ise {after} kadarını buluyor; özgüllük {spec}. Hastanenizde yerel eşiğin vakaların {lo} ile {hi} arasındaki bir kısmını bulması beklenir (%95 GA).",
    res_takeaway_est: "Burada yayınlanan eşik pnömoni vakalarının {before} kadarını buluyor. Yerel eşiğin {after} kadarını bulması bekleniyor; özgüllük {spec}.",
    res_low_auroc: "AUROC 0,70'in altında: model burada pnömoniyi diğer röntgenlerden neredeyse ayıramıyor. Eşik bunu düzeltemez; modeli bu hastanede kullanmayın.",
    res_few_pos: "Yalnızca {pos} pnömoni vakası var: bu eşiğin hastanenizde ulaşacağı duyarlılık çok belirsiz. Bunu yaklaşık ±10 yüzde puana daraltmak için en az {need} vaka gerekir: bu yaygınlıkta yaklaşık {consecutive} ardışık röntgen ya da pnömoni vakalarını ayrıca toplayıp hastanenizdeki pnömoni oranını girin.",
    res_few_pos_enriched: "Yalnızca {pos} pnömoni vakası var: bu eşiğin hastanenizde ulaşacağı duyarlılık çok belirsiz. Bunu yaklaşık ±10 yüzde puana daraltmak için {more} doğrulanmış vaka daha ekleyin (toplam {need}).",
    res_few_neg: "Pnömonisi olmayan yalnızca {neg} röntgen var: özgüllük çok belirsiz. En az {min}, ideal olarak birkaç yüz ekleyin.",
    res_enriched: "Zenginleştirilmiş örnek: olasılıklar, PPV, NPV ve kalibrasyon hatası hastanenizdeki {site} pnömoni oranına göre düzeltildi (bu örnekte {prev}). Duyarlılık, özgüllük, AUROC ve kararların hiçbiri bu orana bağlı değildir.",
    res_unreadable: "{n} dosya okunamadı ve dışarıda bırakıldı.",
    res_no_curve: "ROC eğrisi doğrulamadan hemen sonra çizilir; içe aktarılan ve kayıtlı profillerde yalnızca özet bulunur.",
    res_tech: "Teknik ayrıntılar",
    res_platt: "Platt yeniden kalibrasyonu",
    res_local_thr: "Yerel eşik",
    res_target: "Çalışma noktası",
    res_prev_shift: "Pnömoni oranı: örnek → hastane",
    res_shift: "Kesişim ve eşik kayması (logit)",
    res_model: "Hazırlandığı model",
    res_created: "Oluşturulma",
    res_cli: "İndirilen profil tarayıcı dışında da çalışır:",
    res_study: "Bu, ileriye dönük bir klinik çalışmanın yerini tutmaz; ondan önce yapılması gereken asgari kontroldür.",
    res_restart: "Baştan başla",
    res_download: "Profili indir",
    res_apply: "Bu tarayıcıda kullan",
    res_in_use: "Kullanımda",
    roc_curve: "Röntgenlerinizdeki ROC eğrisi",
    roc_local: "Yerel eşik",
    roc_ci: "Çubuklar: %95 GA",
    roc_x: "1 − özgüllük",
    roc_y: "Duyarlılık",
    roc_aria: "Röntgenlerinizdeki ROC eğrisi, AUROC {auroc}. Yayınlanan eşik: duyarlılık {s1}, özgüllük {sp1}. Yerel eşik: duyarlılık {s2}, özgüllük {sp2}. Eğri boyunca ok tuşlarıyla ilerleyebilirsiniz.",
  },
};

/* ---------------------------------------------------------------- engines */
// Server engine: the FastAPI backend in app/web.py (PyTorch, Grad-CAM, DICOM support).
const ServerEngine = {
  name: "server",
  async init() {},
  modelInfo: () => fetch("api/model").then((r) => (r.ok ? r.json() : null)),
  examples: () => fetch("api/examples").then((r) => r.json()),
  exampleUrl: (file) => `examples/${encodeURIComponent(file)}`,
  async analyse(file) {
    const form = new FormData();
    form.append("file", file, file.name);
    const res = await fetch("api/analyse", { method: "POST", body: form });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.detail || "");
    body.image.src = "data:image/png;base64," + body.image.png;
    body.heatmap.src = "data:image/png;base64," + body.heatmap.png;
    return body;
  },
  // Released-model probability for the calibration batch (the image goes to your own server).
  async score(file) {
    return (await this.analyse(file)).probability;
  },
};
// Browser engine (static hosting): ONNX Runtime Web, see engine-browser.js.
const CONFIG = window.CXR_CONFIG || {};
const engine = CONFIG.engine === "browser" && window.BrowserEngine ? window.BrowserEngine : ServerEngine;

const store = {
  get(k) { try { return localStorage.getItem(k); } catch (e) { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* storage unavailable */ } },
  remove(k) { try { localStorage.removeItem(k); } catch (e) { /* storage unavailable */ } },
};
const Cal = window.SiteCalibration; // site-calibration.js: the maths of `pneumo calibrate`
const SITES_KEY = "cxr-site-profiles"; // every saved profile: one per hospital or X-ray machine
const ACTIVE_KEY = "cxr-site-active"; // the name of the profile in use
const LEGACY_SITE_KEY = "cxr-site-profile"; // the single profile of earlier versions

const $ = (sel) => document.querySelector(sel);
const params = new URLSearchParams(location.search);
const state = {
  lang: (I18N[params.get("lang")] && params.get("lang")) || store.get("cxr-lang") ||
    ((navigator.language || "en").toLowerCase().startsWith("tr") ? "tr" : "en"),
  mode: "overlay",
  opacity: 70,
  brightness: 100,
  contrast: 100,
  invert: false,
  result: null,
  study: null,
  model: null,
  examples: [],
  busy: false,
  engineStatus: engine.name === "browser" ? { phase: "loading", progress: 0 } : { phase: "ready" },
  engineReady: Promise.resolve(),
  sites: [], // saved site profiles (Platt recalibration + local threshold), kept in localStorage
  site: null, // the profile in use, one of `sites`
  siteRemoved: 0, // profiles dropped at start-up because they were fitted for another model
};

const t = (key) => (I18N[state.lang] && I18N[state.lang][key]) ?? I18N.en[key] ?? key;
const locale = () => (state.lang === "tr" ? "tr-TR" : "en-GB");
const pct = (p, digits = 1) => new Intl.NumberFormat(locale(), { style: "percent", minimumFractionDigits: digits, maximumFractionDigits: digits }).format(p);
const num = (x, digits = 3) => new Intl.NumberFormat(locale(), { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(x);
function probText(p) {
  if (p >= 0.999) return "> " + pct(0.999);
  if (p <= 0.001) return "< " + pct(0.001);
  return pct(p);
}
const fmt = (template, vars) => template.replace(/\{(\w+)\}/g, (m, k) => (k in vars ? String(vars[k]) : m));
const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const count = (n) => n.toLocaleString(locale());
/* A 95 % CI as "81–95%" ("%81–95" in Turkish), the percent sign written once; "" when missing. */
function pctRange(ci, digits = 0) {
  if (!Array.isArray(ci) || !isNum(ci[0]) || !isNum(ci[1])) return "";
  const [lo, hi] = [pct(ci[0], digits), pct(ci[1], digits)];
  if (lo.endsWith("%") && hi.endsWith("%")) return `${lo.slice(0, -1).trim()}–${hi}`;
  if (lo.startsWith("%") && hi.startsWith("%")) return `${lo}–${hi.slice(1)}`;
  return `${lo}–${hi}`;
}
/* "{n} files" with the language's singular for 1, if it has one (Turkish keeps the noun singular,
 * so it has no `_one` strings and must not borrow the English ones). */
function tn(key, n, vars = {}) {
  const dict = I18N[state.lang] && key in I18N[state.lang] ? I18N[state.lang] : I18N.en;
  return fmt((n === 1 && dict[`${key}_one`]) || dict[key] || key, { ...vars, n: count(n) });
}
function dateText(iso) {
  const d = /^\d{4}-\d{2}-\d{2}$/.test(iso || "") ? new Date(`${iso}T00:00:00`) : null;
  return d && !Number.isNaN(d.getTime()) ? d.toLocaleDateString(locale()) : iso || "–";
}

/* What the reader sees: the released model's output, or with a site profile the probability
 * recalibrated for that hospital and its local threshold (as OnnxPredictor does). */
function siteView(r) {
  const site = state.site;
  if (!site) return { probability: r.probability, threshold: r.threshold, positive: r.positive, site: null };
  const probability = Cal.applyProfile(site, r.probability);
  return { probability, threshold: site.threshold, positive: probability >= site.threshold, site };
}
const modelId = () =>
  state.model && { name: state.model.name ?? null, version: state.model.version ?? null, threshold: state.model.threshold };

/* The local operating point of a profile: the saved threshold's own counts on the labelled X-rays
 * with Wilson 95 % CIs (`report.local`), or, for a profile from an earlier version, the two-fold
 * held-out estimate without CIs. */
function localMetrics(profile) {
  const r = profile?.report || {};
  return r.local ? { ...r.local, counted: true } : { ...(r.after_held_out_estimate || {}), counted: false };
}

/* Saved profiles live in localStorage: the list, plus the name of the one in use. The single
 * profile of earlier versions is moved into the list once. */
function loadSites() {
  const sites = [];
  const add = (p) => { if (!sites.some((q) => q.site === p.site)) sites.push(p); };
  try {
    const saved = JSON.parse(store.get(SITES_KEY) || "[]");
    for (const data of Array.isArray(saved) ? saved : []) {
      try { add(Cal.profileFrom(data)); } catch (e) { /* skip a damaged entry */ }
    }
  } catch (e) { /* an unreadable list: start empty */ }
  let active = store.get(ACTIVE_KEY);
  const legacy = store.get(LEGACY_SITE_KEY);
  if (legacy) {
    try {
      const p = Cal.parseProfile(legacy);
      add(p);
      active = p.site;
    } catch (e) { /* a damaged profile is dropped */ }
    store.remove(LEGACY_SITE_KEY);
  }
  state.sites = sites;
  state.site = sites.find((p) => p.site === active) || null;
  saveSites();
}

function saveSites() {
  if (state.sites.length) store.set(SITES_KEY, JSON.stringify(state.sites));
  else store.remove(SITES_KEY);
  if (state.site) store.set(ACTIVE_KEY, state.site.site);
  else store.remove(ACTIVE_KEY);
}

const sortedSites = () => [...state.sites].sort((a, b) => a.site.localeCompare(b.site, locale()));
function uniqueSiteName(base) {
  const taken = new Set(state.sites.map((p) => p.site));
  let name = base;
  for (let k = 2; taken.has(name); k++) name = `${base}-${k}`;
  return name;
}

/* ------------------------------------------------------------- rendering */
function applyI18n() {
  document.documentElement.lang = state.lang;
  document.title = t("app_title");
  document.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = t(el.dataset.i18n); });
  document.querySelectorAll("[data-i18n-aria]").forEach((el) => el.setAttribute("aria-label", t(el.dataset.i18nAria)));
  document.querySelectorAll("[data-i18n-ph]").forEach((el) => { el.placeholder = t(el.dataset.i18nPh); });
  document.querySelectorAll("[data-lang]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.lang === state.lang)));
  if (engine.name === "browser") $(".drop-hint").textContent = t("drop_hint_browser");
  const siteInput = $("#calib-site"); // the default name follows the language; a typed name stays
  if (Object.values(I18N).some((l) => l.calib_site_default === siteInput.value)) siteInput.value = t("calib_site_default");
  renderEngine();
  renderSamples();
  renderModel();
  renderSite();
  renderResult();
  renderCalib();
}

function renderEngine() {
  const browser = engine.name === "browser";
  $("#privacy-note").hidden = !browser;
  $("#api-link").hidden = browser;
  const status = $("#engine-status");
  const s = state.engineStatus;
  status.hidden = !browser || (s.phase === "ready" && Boolean(state.result));
  if (!browser) return;
  status.className = "engine-status " + s.phase;
  if (s.phase === "loading") {
    const mb = s.total ? ` · ${(s.got / 1e6).toFixed(0)} / ${(s.total / 1e6).toFixed(0)} MB` : "";
    status.textContent = `${t("model_loading")} ${pct(s.progress || 0, 0)}${mb}`;
  } else if (s.phase === "ready") {
    status.textContent = `✓ ${t("model_ready")}`;
  } else {
    status.textContent = t("model_failed");
  }
}

function renderSamples() {
  const list = $("#samples");
  list.replaceChildren();
  for (const ex of state.examples) {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "sample";
    btn.setAttribute("aria-current", String(state.study?.sample?.file === ex.file));
    btn.addEventListener("click", () => loadSample(ex));
    const img = document.createElement("img");
    img.src = engine.exampleUrl(ex.file);
    img.alt = "";
    img.loading = "lazy";
    const text = document.createElement("span");
    text.className = "sample-text";
    const title = document.createElement("span");
    title.className = "sample-title";
    title.textContent = `${t(ex.population)} · ${ex.view}`;
    const src = document.createElement("span");
    src.className = "sample-src";
    src.textContent = t(`src_${ex.source}`);
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.textContent = t(`ref_${ex.reference}`);
    text.append(title, src, chip);
    btn.append(img, text);
    li.append(btn);
    list.append(li);
  }
}

function renderModel() {
  const m = state.model;
  if (!m) return;
  $("#model-thr").textContent = pct(m.threshold);
  $("#model-version").textContent = m.version;
  const body = $("#perf-body");
  body.replaceChildren();
  const rows = [["kermany", "ped_long"], ["rsna", "adult_long"]];
  const addRow = (cells, className) => {
    const tr = document.createElement("tr");
    if (className) tr.className = className;
    for (const v of cells) {
      const td = document.createElement("td");
      td.textContent = v;
      tr.append(td);
    }
    body.append(tr);
  };
  for (const [key, label] of rows) {
    const met = m.test_metrics?.[key];
    if (met) addRow([t(label), pct(met.sensitivity), pct(met.specificity), num(met.auroc)]);
  }
  if (state.site) {
    const r = state.site.report || {};
    const loc = localMetrics(state.site);
    const show = (v, f) => (isNum(v) ? f(v) : "–");
    addRow(
      [fmt(t("site_row"), { site: state.site.site }), show(loc.sensitivity, pct), show(loc.specificity, pct), show(r.auroc, num)],
      "site-row",
    );
  }
}

/* Rebuild a profile <select>, keeping `selected` (or the current choice) when it still exists. */
function fillProfileSelect(select, profiles, selected = select.value) {
  select.replaceChildren(...profiles.map((p) => new Option(p.site, p.site)));
  if (profiles.some((p) => p.site === selected)) select.value = selected;
}

function renderSite() {
  const s = state.site;
  const saved = sortedSites();
  $("#site-off").hidden = Boolean(s);
  $("#site-on").hidden = !s;
  const removed = $("#site-removed");
  removed.hidden = !state.siteRemoved;
  if (state.siteRemoved) removed.textContent = tn("site_removed", state.siteRemoved);
  $("#site-saved").hidden = Boolean(s) || !saved.length;
  if (!s && saved.length) fillProfileSelect($("#site-saved-select"), saved);
  $("#site-switch").hidden = !s || saved.length < 2;
  if (!s) return;
  if (saved.length > 1) fillProfileSelect($("#site-switch-select"), saved, s.site);
  const loc = localMetrics(s);
  $("#site-badge-text").textContent = fmt(t("site_badge"), { site: s.site });
  $("#site-thr").textContent = pct(s.threshold);
  const expected = $("#site-expected");
  expected.replaceChildren();
  if (isNum(loc.sensitivity) && isNum(loc.specificity)) {
    expected.append(`${pct(loc.sensitivity, 0)} / ${pct(loc.specificity, 0)}`);
    const sens = pctRange(loc.sensitivity_ci95);
    const spec = pctRange(loc.specificity_ci95);
    if (sens && spec) {
      const ci = document.createElement("span");
      ci.className = "ci";
      ci.textContent = fmt(t("site_ci"), { sens, spec });
      expected.append(ci);
    }
  } else {
    expected.textContent = "–";
  }
  $("#site-basis").textContent = fmt(t("site_basis_value"), { n: count(s.n), pos: count(s.n_positive), date: dateText(s.created) });
}

function regionText(region) {
  return `${t("side_" + region.side)}, ${t("zone_" + region.zone)}`;
}

function renderResult() {
  const r = state.result;
  $("#placeholder").hidden = Boolean(r) || Boolean(state.error);
  $("#result-card").hidden = !r;
  $("#error-card").hidden = !state.error;
  if (state.error) $("#error-text").textContent = state.error;
  if (!r) return;

  const v = siteView(r);
  const status = $("#status");
  status.className = "status " + (v.positive ? "positive" : "negative");
  status.querySelector("use").setAttribute("href", v.positive ? "#i-alert" : "#i-check");
  $("#status-title").textContent = t(v.positive ? "pos_title" : "neg_title");
  $("#status-sub").textContent = t((v.positive ? "pos_sub" : "neg_sub") + (v.site ? "_site" : ""));
  $("#borderline").hidden = Math.abs(v.probability - v.threshold) >= 0.1;

  const caption = t(v.site ? "prob_caption_site" : "prob_caption");
  $("#prob-value").textContent = probText(v.probability);
  $("#prob-caption").textContent = caption;
  const meter = $("#meter");
  meter.className = "meter" + (v.positive ? " positive" : "");
  meter.setAttribute("aria-label", `${caption}: ${probText(v.probability)}; ${t("threshold")}: ${pct(v.threshold)}`);
  $("#meter-fill").style.width = `${(v.probability * 100).toFixed(2)}%`;
  $("#meter-tick").style.left = `${(v.threshold * 100).toFixed(2)}%`;
  const thr = $("#meter-thr");
  thr.style.left = `${(v.threshold * 100).toFixed(2)}%`;
  thr.textContent = `${t("threshold_short")} ${pct(v.threshold)}`;
  $("#site-note").hidden = !v.site;
  if (v.site) {
    $("#site-note-text").textContent = fmt(t("site_note"), { site: v.site.site, p: probText(r.probability), t: pct(r.threshold) });
  }

  $("#evidence").textContent = regionText(r.region);
  const sample = state.study?.sample;
  $("#ref-row").hidden = !sample;
  if (sample) {
    const truthPositive = sample.reference === "pneumonia";
    const agrees = truthPositive === v.positive;
    const dd = $("#reference");
    dd.replaceChildren();
    const label = document.createElement("span");
    label.textContent = `${t(sample.reference)} · `;
    const verdict = document.createElement("span");
    verdict.className = agrees ? "agree" : "disagree";
    verdict.textContent = (agrees ? "✓ " : "✗ ") + t(agrees ? "agrees" : "disagrees");
    dd.append(label, verdict);
  }
  const device = r.device ? ` · ${r.device}` : "";
  $("#elapsed").textContent = `${Math.round(r.inference_ms)} ms${device}`;
  $("#info-file").textContent = state.study?.name || "–";
  $("#info-size").textContent = `${r.image.width} × ${r.image.height}`;
  $("#info-time").textContent = state.study?.at?.toLocaleTimeString(locale(), { hour: "2-digit", minute: "2-digit" }) || "–";
  $("#print-meta").textContent = `${state.study?.name || ""} · ${state.study?.at?.toLocaleString(locale()) || ""}`;
  renderViewer();
}

function renderViewer() {
  const r = state.result;
  $("#empty").hidden = Boolean(r);
  $("#frames").hidden = !r;
  $("#legend").hidden = !r || state.mode === "original";
  $(".toolbar").classList.toggle("disabled", !r);
  document.querySelectorAll("[data-mode]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mode === state.mode)));
  $("#opacity").disabled = state.mode === "original";
  if (!r) return;

  const baseSrc = r.image.src;
  const heatSrc = r.heatmap.src;
  const filter = `brightness(${state.brightness}%) contrast(${state.contrast}%)${state.invert ? " invert(1)" : ""}`;
  const a = $("#frame-a");
  const b = $("#frame-b");
  const split = state.mode === "split";
  b.hidden = !split;

  const setup = (frame, withOverlay, tag) => {
    const base = frame.querySelector(".base");
    const over = frame.querySelector(".overlay");
    if (base.src !== baseSrc) base.src = baseSrc;
    if (over.src !== heatSrc) over.src = heatSrc;
    base.style.filter = filter;
    over.hidden = !withOverlay;
    over.style.opacity = String(state.opacity / 100);
    frame.classList.toggle("show-peak", withOverlay);
    const peak = frame.querySelector(".peak");
    peak.style.left = `${r.region.x * 100}%`;
    peak.style.top = `${r.region.y * 100}%`;
    frame.querySelector(".frame-tag").textContent = split ? t(tag) : "";
  };
  setup(a, state.mode === "overlay", "tag_original");
  if (split) {
    setup(a, false, "tag_original");
    setup(b, true, "tag_overlay");
  }
  fitFrames();
}

/* Fit each frame inside the stage while keeping the image aspect ratio. */
function fitFrames() {
  const r = state.result;
  if (!r) return;
  const frames = $("#frames");
  const n = state.mode === "split" ? 2 : 1;
  const gap = 14;
  const availW = (frames.clientWidth - gap * (n - 1)) / n;
  const availH = frames.clientHeight || $("#stage").clientHeight - 28;
  const ar = r.image.width / r.image.height;
  let w = availW;
  let h = w / ar;
  if (h > availH) { h = availH; w = h * ar; }
  for (const id of ["#frame-a", "#frame-b"]) {
    const f = $(id);
    f.style.width = `${Math.max(0, Math.floor(w))}px`;
    f.style.height = `${Math.max(0, Math.floor(h))}px`;
  }
}

/* --------------------------------------------------------------- actions */
async function analyse(file, sample = null) {
  if (state.busy) return;
  state.busy = true;
  state.error = null;
  $("#busy").hidden = false;
  try {
    await state.engineReady;
    const result = await engine.analyse(file);
    for (const old of [state.result?.image?.src, state.result?.heatmap?.src]) {
      if (old && old.startsWith("blob:")) URL.revokeObjectURL(old);
    }
    state.result = result;
    state.study = { name: file.name, sample, at: new Date() };
  } catch (err) {
    state.result = null;
    state.study = null;
    state.error = (err.code && t("err_" + err.code)) || err.message || t("error_generic");
  } finally {
    state.busy = false;
    $("#busy").hidden = true;
    renderEngine();
    renderSamples();
    renderResult();
    renderViewer();
  }
}

async function loadSample(ex) {
  const res = await fetch(engine.exampleUrl(ex.file));
  const blob = await res.blob();
  await analyse(new File([blob], ex.file, { type: blob.type }), ex);
}

function reportText() {
  const r = state.result;
  if (!r) return "";
  const m = state.model;
  const v = siteView(r);
  const lines = [
    `${t("report_header")} — ${t("ruo")}`,
    `${t("info_file")}: ${state.study?.name || "-"} (${r.image.width} × ${r.image.height})`,
    `${t("info_loaded")}: ${state.study?.at?.toLocaleString(locale()) || "-"}`,
    "",
    `${t("report_result")}: ${t(v.positive ? "pos_title" : "neg_title")}`,
    `${v.site ? t("prob_caption_site") : t("report_prob")}: ${probText(v.probability)} (${t("threshold").toLowerCase()} ${pct(v.threshold)})`,
    `${t("evidence")}: ${regionText(r.region)}`,
  ];
  if (Math.abs(v.probability - v.threshold) < 0.1) lines.push(t("borderline"));
  if (v.site) {
    const s = v.site;
    lines.push(`${t("report_site")}: ${fmt(t("report_site_line"), { site: s.site, t: pct(s.threshold), n: count(s.n), pos: count(s.n_positive), date: dateText(s.created), p: probText(r.probability) })}`);
  }
  if (m) {
    lines.push("", `${t("report_model")}: ConvNeXt-Tiny (${(m.train_sources || []).join(" + ")}), v${m.version}`);
    const k = m.test_metrics?.kermany;
    const s = m.test_metrics?.rsna;
    if (k && s) {
      lines.push(
        `${t("report_perf")}: ${t("ped_long")} ${t("sens").toLowerCase()} ${pct(k.sensitivity)}, ${t("spec").toLowerCase()} ${pct(k.specificity)}; ` +
          `${t("adult_long")} ${t("sens").toLowerCase()} ${pct(s.sensitivity)}, ${t("spec").toLowerCase()} ${pct(s.specificity)}`,
      );
    }
  }
  lines.push("", t("disclaimer"));
  return lines.join("\n");
}

async function copyReport() {
  const text = reportText();
  try {
    await navigator.clipboard.writeText(text);
  } catch (e) {
    const ta = document.createElement("textarea");
    ta.value = text;
    document.body.append(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
  }
  const label = $("#copy-label");
  label.textContent = t("copied");
  setTimeout(() => { label.textContent = t("copy"); }, 1600);
}

/* ------------------------------------------- your hospital: local calibration */
// The steps of `pneumo calibrate`, run in this page: every image is read locally and only the
// released model's probability for it is kept, in memory. Nothing is uploaded or stored except
// the profile the user chooses to keep (aggregate numbers only).
const calib = {
  files: { 1: [], 0: [] },
  skipped: 0,
  dicom: 0,
  folderLabel: 1,
  step: "setup", // setup | progress | results
  cancel: false,
  scores: null, // {signature, probs, labels, unreadable}: reused when only the target changes
  view: null, // {profile, roc, fresh, unreadable}: what the results step shows
  run: null, // the view of the latest validation run, kept to show its curve again under Details
  error: "",
  rocIndex: -1,
};
const imageTypes = () => (engine.name === "browser" ? /\.(png|jpe?g)$/i : /\.(png|jpe?g|dcm)$/i);
const fileKey = (f) => `${f.name}|${f.size}|${f.lastModified}`;
const targetOf = (select) => (select.value === "youden" ? null : Number(select.value));
const targetText = (ts) => (ts == null ? t("target_youden") : `${t("row_sens")} ${pct(ts, 0)}`);
const slug = (s) =>
  String(s).toLowerCase().replace(/ı/g, "i").normalize("NFKD").replace(/[̀-ͯ]/g, "")
    .replace(/[^a-z0-9_-]+/g, "-").replace(/^-+|-+$/g, "") || "site";
const sameProfile = (a, b) =>
  Boolean(a && b) && a.site === b.site && a.platt_a === b.platt_a && a.platt_b === b.platt_b && a.threshold === b.threshold;

function openCalib(details = false) {
  state.siteRemoved = 0;
  renderSite();
  if (details && state.site) {
    const fromRun = sameProfile(calib.run?.profile, state.site);
    calib.view = fromRun ? calib.run : { profile: state.site, roc: null, fresh: false, unreadable: 0 };
    calib.step = "results";
  }
  renderCalib();
  if (!$("#calib").open) $("#calib").showModal();
}

/* A new profile for another X-ray machine: an empty setup step and a name to fill in. */
function addMachine() {
  Object.assign(calib, { files: { 1: [], 0: [] }, skipped: 0, dicom: 0, scores: null, view: null, error: "", step: "setup" });
  $("#calib-site").value = "";
  $("#calib-prev").value = "";
  $("#calib-prev").removeAttribute("aria-invalid");
  openCalib(false);
  $("#calib-site").focus();
}

/* The hospital's pneumonia share from the optional field, as a fraction: null when the field is
 * empty (consecutive X-rays), NaN when it is not a percentage between 0.1 and 99. */
function sitePrevalenceInput() {
  const raw = $("#calib-prev").value.replace(/%/g, "").replace(",", ".").trim();
  if (!raw) return null;
  const v = Number(raw);
  return isNum(v) && v >= 0.1 && v <= 99 ? v / 100 : NaN;
}

function addCalibFiles(label, files) {
  const keys = new Set([...calib.files[1], ...calib.files[0]].map(fileKey));
  const ok = imageTypes();
  for (const f of files) {
    if (!ok.test(f.name)) {
      if (/\.dcm$/i.test(f.name)) calib.dicom += 1;
      else if (!f.name.startsWith(".") && !/^(thumbs\.db|desktop\.ini)$/i.test(f.name)) calib.skipped += 1;
    } else if (keys.has(fileKey(f))) {
      calib.skipped += 1;
    } else {
      keys.add(fileKey(f));
      calib.files[label].push(f);
    }
  }
  calib.error = "";
  renderCalib();
}

/* Files of a drop, walking into dropped folders. The entries must be taken synchronously,
 * before the drop event returns; synthetic drops have none and fall back to dt.files. */
function readDrop(dt) {
  const entries = [...(dt.items || [])].map((it) => (it.webkitGetAsEntry ? it.webkitGetAsEntry() : null));
  if (!entries.length || entries.some((e) => !e)) return Promise.resolve([...(dt.files || [])]);
  const out = [];
  const fileOf = (entry) => new Promise((resolve, reject) => entry.file(resolve, reject));
  const batchOf = (reader) => new Promise((resolve, reject) => reader.readEntries(resolve, reject));
  async function walk(entry) {
    if (entry.isFile) {
      out.push(await fileOf(entry));
    } else if (entry.isDirectory) {
      const reader = entry.createReader();
      for (let batch = await batchOf(reader); batch.length; batch = await batchOf(reader)) {
        for (const e of batch) await walk(e);
      }
    }
  }
  return (async () => {
    for (const e of entries) await walk(e);
    return out;
  })();
}

function duration(ms) {
  const s = Math.max(1, Math.round(ms / 1000));
  const [value, unit] = s < 60 ? [s, "second"] : [Math.round(s / 60), "minute"];
  try {
    return new Intl.NumberFormat(locale(), { style: "unit", unit, unitDisplay: "short" }).format(value);
  } catch (e) {
    return `${value} ${unit === "second" ? "s" : "min"}`;
  }
}

function renderProgress(done, total, msPerImage, unreadable, waiting = false) {
  const share = total ? done / total : 0;
  $("#calib-progress-text").textContent = fmt(t("calib_scoring"), { i: count(Math.min(done + 1, total)), n: count(total) });
  $("#calib-progress-fill").style.width = `${(share * 100).toFixed(1)}%`;
  $("#calib-progressbar").setAttribute("aria-valuenow", String(Math.round(share * 100)));
  const notes = [];
  if (waiting) notes.push(t("calib_loading_model"));
  if (msPerImage && done >= 3 && done < total) notes.push(fmt(t("calib_eta"), { t: duration((total - done) * msPerImage) }));
  if (unreadable) notes.push(tn("calib_unreadable", unreadable));
  $("#calib-progress-sub").textContent = notes.join(" · ");
}

async function scoreFiles() {
  const jobs = [...calib.files[1].map((f) => [f, 1]), ...calib.files[0].map((f) => [f, 0])];
  calib.cancel = false;
  calib.step = "progress";
  renderCalib();
  renderProgress(0, jobs.length, 0, 0, state.engineStatus.phase === "loading");
  try {
    await state.engineReady;
  } catch (e) {
    calib.error = t("model_failed");
    calib.step = "setup";
    renderCalib();
    return null;
  }
  const probs = [];
  const labels = [];
  let unreadable = 0;
  const t0 = performance.now();
  for (let i = 0; i < jobs.length; i++) {
    if (calib.cancel) {
      calib.step = "setup";
      renderCalib();
      return null;
    }
    const [file, label] = jobs[i];
    try {
      probs.push(await engine.score(file));
      labels.push(label);
    } catch (e) {
      unreadable += 1;
    }
    renderProgress(i + 1, jobs.length, (performance.now() - t0) / (i + 1), unreadable);
  }
  return { probs, labels, unreadable };
}

async function runCalibration() {
  if (Number.isNaN(sitePrevalenceInput())) {
    calib.error = t("calib_err_prev");
    $("#calib-prev").setAttribute("aria-invalid", "true");
    renderCalib();
    $("#calib-prev").focus();
    return;
  }
  const signature = [1, 0].flatMap((label) => calib.files[label].map((f) => `${label}|${fileKey(f)}`)).join("\n");
  if (calib.scores?.signature !== signature) {
    const scored = await scoreFiles();
    if (!scored) return;
    calib.scores = { signature, ...scored };
  }
  fitCalibration();
}

function fitCalibration() {
  const { probs, labels, unreadable } = calib.scores;
  const nPos = labels.filter(Boolean).length;
  calib.step = "setup";
  if (Math.min(nPos, labels.length - nPos) < 2) {
    calib.error = t("calib_err_classes");
  } else {
    try {
      const sitePrevalence = sitePrevalenceInput();
      const profile = Cal.calibrateSite(probs, labels, {
        site: $("#calib-site").value.trim().slice(0, 40) || uniqueSiteName(t("calib_site_default")),
        modelThreshold: state.model.threshold,
        targetSensitivity: targetOf($("#calib-target")),
        model: modelId(),
        sitePrevalence: Number.isNaN(sitePrevalence) ? null : sitePrevalence,
      });
      calib.view = calib.run = { profile, roc: Cal.rocCurve(labels, probs), fresh: true, unreadable };
      calib.error = "";
      calib.rocIndex = -1;
      calib.step = "results";
    } catch (e) {
      calib.error = fmt(t("calib_err_failed"), { msg: e.message });
    }
  }
  renderCalib();
}

async function importProfile(file) {
  try {
    let profile;
    try {
      profile = Cal.parseProfile(await file.text());
    } catch (e) {
      throw new Error(fmt(t("calib_err_import"), { msg: t(e.code === "json" ? "calib_err_json" : "calib_err_fields") }));
    }
    if (!Cal.fitsModel(profile, modelId())) {
      throw new Error(fmt(t("calib_err_model"), { name: profile.report?.model?.name || "?" }));
    }
    calib.view = { profile, roc: null, fresh: false, unreadable: 0 };
    calib.error = "";
    calib.step = "results";
  } catch (e) {
    calib.error = e.message;
    calib.step = "setup";
  }
  renderCalib();
}

function downloadProfile(profile) {
  const blob = new Blob([JSON.stringify(profile, null, 2) + "\n"], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${slug(profile.site)}.json`;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

function refreshSite() {
  saveSites();
  renderModel();
  renderSite();
  renderResult();
}

/* Save the profile (replacing one of the same name, after asking) and use it. */
function useProfile(profile) {
  const same = state.sites.find((p) => p.site === profile.site);
  if (same && !sameProfile(same, profile) && !window.confirm(fmt(t("site_replace_confirm"), { site: profile.site }))) return;
  state.sites = [...state.sites.filter((p) => p.site !== profile.site), profile];
  state.site = profile;
  state.siteRemoved = 0;
  $("#calib").close();
  refreshSite();
}

function activateSite(name) {
  state.site = state.sites.find((p) => p.site === name) || null;
  state.siteRemoved = 0;
  refreshSite();
}

/* Back to the released threshold; saved profiles stay saved. */
function turnOffSite() {
  state.site = null;
  refreshSite();
}

function deleteSite() {
  const s = state.site;
  if (!s || !window.confirm(fmt(t("site_delete_confirm"), { site: s.site }))) return;
  state.sites = state.sites.filter((p) => p !== s);
  state.site = null;
  refreshSite();
}

function renderCalib() {
  if (!Cal) return;
  for (const step of ["setup", "progress", "results"]) $(`#calib-${step}`).hidden = calib.step !== step;
  for (const label of [1, 0]) {
    const n = calib.files[label].length;
    const el = $(`#calib-count-${label}`);
    el.textContent = n ? tn("calib_count", n) : t("calib_none");
    el.classList.toggle("empty", !n);
    document.querySelector(`[data-clear="${label}"]`).disabled = !n;
  }
  const skipped = [];
  if (calib.dicom) skipped.push(tn("calib_skipped_dicom", calib.dicom));
  if (calib.skipped) skipped.push(tn("calib_skipped", calib.skipped));
  $("#calib-skipped").hidden = !skipped.length;
  $("#calib-skipped").textContent = skipped.join(" ");
  // How many cases the chosen operating point needs (Buderer), against what has been added.
  const pos = calib.files[1].length;
  const neg = calib.files[0].length;
  const need = Cal.requiredPositives(targetOf($("#calib-target")));
  const enough = pos >= need && neg >= Cal.MIN_PER_CLASS;
  const vars = { need: count(need), pos: count(pos), neg: count(neg), min: count(Cal.MIN_PER_CLASS) };
  $("#calib-need").textContent = [
    Math.min(pos, neg) < 2 ? t("calib_need_start") : "",
    fmt(t(enough ? "calib_need_ok" : "calib_need"), vars),
  ].filter(Boolean).join(" ");
  $("#calib-need").classList.toggle("ok", enough);
  $("#calib-run").disabled = !state.model || calib.files[1].length < 2 || calib.files[0].length < 2;
  $("#calib-import").disabled = !state.model;
  $("#calib-error").hidden = !calib.error;
  $("#calib-error").textContent = calib.error;
  if (calib.step === "results" && calib.view) renderCalibResults();
}

/* A smaller second line inside a table cell or a value (a CI, a prevalence note). */
function addSubline(el, text) {
  if (!text) return;
  const span = document.createElement("span");
  span.className = "ci";
  span.textContent = text;
  el.append(span);
}

/* The warnings of a profile, built from its numbers so they can be translated (the English
 * report.warnings of `pneumo calibrate` say the same). */
function calibWarnings(profile, unreadable) {
  const r = profile.report || {};
  const nPos = profile.n_positive;
  const nNeg = profile.n - nPos;
  const sitePrev = isNum(r.site_prevalence) ? r.site_prevalence : null;
  const samplePrev = isNum(r.prevalence) ? r.prevalence : nPos / profile.n;
  const need = isNum(r.required_positives) ? r.required_positives : Cal.requiredPositives(profile.target_sensitivity);
  const warnings = [];
  if (isNum(r.auroc) && r.auroc < 0.7) warnings.push(t("res_low_auroc"));
  if (nPos < need) {
    const vars = { pos: count(nPos), need: count(need), more: count(need - nPos) };
    // Consecutive X-rays hold cases at the hospital's prevalence: rounded up to tens, as in Python.
    vars.consecutive = count(Math.ceil(need / (sitePrev ?? samplePrev) / 10) * 10);
    warnings.push(fmt(t(sitePrev == null ? "res_few_pos" : "res_few_pos_enriched"), vars));
  }
  if (nNeg < Cal.MIN_PER_CLASS) warnings.push(fmt(t("res_few_neg"), { neg: count(nNeg), min: count(Cal.MIN_PER_CLASS) }));
  if (unreadable) warnings.push(tn("res_unreadable", unreadable));
  return warnings;
}

function renderCalibResults() {
  const { profile, roc, fresh, unreadable } = calib.view;
  const r = profile.report || {};
  const before = r.before || {};
  const loc = localMetrics(profile);
  const show = (v, f = pct) => (isNum(v) ? f(v) : "–");
  const sitePrev = isNum(r.site_prevalence) ? r.site_prevalence : null;
  const samplePrev = isNum(r.prevalence) ? r.prevalence : profile.n_positive / profile.n;

  $("#res-auroc").textContent = show(r.auroc, num);
  const [lo, hi] = r.auroc_ci95 || [];
  $("#res-ci").textContent = isNum(lo) && isNum(hi) ? fmt(t("res_ci"), { lo: num(lo), hi: num(hi) }) : "";
  $("#res-n").textContent = count(profile.n);
  $("#res-n-sub").textContent = sitePrev == null
    ? fmt(t("res_n_sub"), { p: count(profile.n_positive), prev: show(samplePrev) })
    : fmt(t("res_n_sub_enriched"), { p: count(profile.n_positive), prev: show(samplePrev), site: pct(sitePrev) });
  $("#res-thr").textContent = pct(profile.threshold);
  $("#res-thr-sub").textContent = fmt(t("res_thr_sub"), { target: targetText(profile.target_sensitivity) });

  // Both columns with their Wilson 95 % CIs; PPV, NPV and ECE at the hospital's prevalence when
  // the sample was enriched.
  $("#res-col-released").textContent = `${t("col_released")} · ${show(before.threshold)}`;
  $("#res-col-local").textContent = `${t("col_local")} · ${pct(profile.threshold)}`;
  const body = $("#res-table");
  body.replaceChildren();
  for (const [label, key] of [["row_sens", "sensitivity"], ["row_spec", "specificity"], ["row_ppv", "ppv"], ["row_npv", "npv"], ["row_ece", "ece"]]) {
    const f = key === "ece" ? (v) => num(v, 3) : pct;
    const tr = document.createElement("tr");
    const head = document.createElement("td");
    head.textContent = t(label);
    if (sitePrev != null && ["ppv", "npv", "ece"].includes(key)) addSubline(head, fmt(t("row_at_site"), { site: pct(sitePrev) }));
    tr.append(head);
    for (const m of [before, loc]) {
      const td = document.createElement("td");
      td.textContent = show(m[key], f);
      if (isNum(m[key])) addSubline(td, pctRange(m[`${key}_ci95`]));
      tr.append(td);
    }
    body.append(tr);
  }
  $("#res-local-note").textContent = t(loc.counted ? "res_local_note" : "res_heldout");
  const sensCi = loc.counted ? loc.sensitivity_ci95 : null;
  let takeaway = "";
  if (isNum(before.sensitivity) && isNum(loc.sensitivity)) {
    const vars = { before: pct(before.sensitivity, 0), after: pct(loc.sensitivity, 0), spec: show(loc.specificity, (v) => pct(v, 0)) };
    takeaway = pctRange(sensCi)
      ? fmt(t("res_takeaway"), { ...vars, lo: pct(sensCi[0], 0), hi: pct(sensCi[1], 0) })
      : fmt(t("res_takeaway_est"), vars);
  }
  $("#res-takeaway").textContent = takeaway;

  const note = (text, kind) => {
    const p = document.createElement("p");
    p.className = kind === "warn" ? "calib-warn" : "calib-note";
    p.innerHTML = `<svg class="icon"><use href="#${kind === "warn" ? "i-alert" : "i-info"}"/></svg><span></span>`;
    p.lastChild.textContent = text;
    return p;
  };
  const notes = [];
  if (sitePrev != null) notes.push(fmt(t("res_enriched"), { site: pct(sitePrev), prev: show(samplePrev) }));
  if (!roc) notes.push(t("res_no_curve"));
  $("#res-warnings").replaceChildren(
    ...calibWarnings(profile, unreadable).map((text) => note(text, "warn")),
    ...notes.map((text) => note(text, "info")),
  );

  $(".calib-grid").classList.toggle("no-chart", !roc);
  $("#res-roc-figure").hidden = !roc;
  $("#res-roc-tip").hidden = true;
  if (roc) {
    drawRoc($("#res-roc"), roc, before, loc);
    const withCi = (m, key) => {
      const range = pctRange(m[`${key}_ci95`]);
      return show(m[key]) + (range ? ` (${fmt(t("res_ci_short"), { range })})` : "");
    };
    $("#res-roc").setAttribute(
      "aria-label",
      fmt(t("roc_aria"), {
        auroc: show(r.auroc, num),
        s1: withCi(before, "sensitivity"), sp1: withCi(before, "specificity"),
        s2: withCi(loc, "sensitivity"), sp2: withCi(loc, "specificity"),
      }),
    );
  }
  $("#res-target-field").hidden = !fresh;
  if (fresh) $("#res-target").value = $("#calib-target").value;

  const model = r.model ? [r.model.name, r.model.version && `v${r.model.version}`].filter(Boolean).join(" ") : "–";
  const tech = [
    ["res_platt", `a = ${num(profile.platt_a, 3)}, b = ${num(profile.platt_b, 3)}`],
    ["res_local_thr", num(profile.threshold, 4)],
    ["res_target", targetText(profile.target_sensitivity)],
  ];
  if (sitePrev != null && isNum(r.prior_shift)) {
    tech.push(
      ["res_prev_shift", `${pct(samplePrev)} → ${pct(sitePrev)}`],
      ["res_shift", `${r.prior_shift >= 0 ? "+" : "−"}${num(Math.abs(r.prior_shift), 3)}`],
    );
  }
  tech.push(["res_model", model], ["res_created", dateText(profile.created)]);
  $("#res-tech").replaceChildren(
    ...tech.map(([label, value]) => {
      const div = document.createElement("div");
      const dt = document.createElement("dt");
      const dd = document.createElement("dd");
      dt.textContent = t(label);
      dd.textContent = value;
      div.append(dt, dd);
      return div;
    }),
  );
  const file = `${slug(profile.site)}.json`;
  $("#res-cli").textContent = `pneumo predict study.dcm --site-profile ${file}\nSITE_PROFILE=${file} uvicorn app.api:app`;
  const inUse = sameProfile(state.site, profile);
  $("#res-apply").disabled = inUse;
  $("#res-apply").textContent = t(inUse ? "res_in_use" : "res_apply");
}

/* ROC curve: slot 1 (accent) for the curve and the local operating point, slot 2 (orange) for the
 * released threshold, recessive hairline grid, direct labels plus a legend, hover / arrow-key
 * readout. Both points are counted on these X-rays, so they sit on the curve; their bars are the
 * Wilson 95 % CIs of sensitivity (vertical) and specificity (horizontal). */
const ROC = { W: 280, H: 262, L: 44, R: 12, T: 12, B: 42 };
const SVG_NS = "http://www.w3.org/2000/svg";
function svgEl(parent, tag, attrs, text) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
  if (text != null) el.textContent = text;
  parent.append(el);
  return el;
}
const rocX = (v) => ROC.L + v * (ROC.W - ROC.L - ROC.R);
const rocY = (v) => ROC.T + (1 - v) * (ROC.H - ROC.T - ROC.B);

function drawRoc(svg, roc, before, local) {
  svg.setAttribute("viewBox", `0 0 ${ROC.W} ${ROC.H}`);
  svg.replaceChildren();
  const r2 = (v) => v.toFixed(2);
  for (const v of [0, 0.5, 1]) {
    svgEl(svg, "line", { class: "grid", x1: rocX(v), x2: rocX(v), y1: rocY(0), y2: rocY(1) });
    svgEl(svg, "line", { class: "grid", x1: rocX(0), x2: rocX(1), y1: rocY(v), y2: rocY(v) });
    svgEl(svg, "text", { class: "tick", x: rocX(v), y: rocY(0) + 15, "text-anchor": "middle" }, pct(v, 0));
    svgEl(svg, "text", { class: "tick", x: rocX(0) - 6, y: rocY(v) + 3.5, "text-anchor": "end" }, pct(v, 0));
  }
  svgEl(svg, "line", { class: "grid", x1: rocX(0), y1: rocY(0), x2: rocX(1), y2: rocY(1) }); // chance
  svgEl(svg, "text", { class: "axis-title", x: rocX(0.5), y: ROC.H - 6, "text-anchor": "middle" }, t("roc_x"));
  svgEl(svg, "text", { class: "axis-title", transform: `translate(12 ${rocY(0.5)}) rotate(-90)`, "text-anchor": "middle" }, t("roc_y"));
  const d = "M" + roc.fpr.map((f, i) => `${r2(rocX(f))},${r2(rocY(roc.tpr[i]))}`).join("L");
  svgEl(svg, "path", { class: "area", d: `${d}L${rocX(1)},${rocY(0)}L${rocX(0)},${rocY(0)}Z` });
  svgEl(svg, "path", { class: "curve", d });
  const marks = [
    { cls: "released", m: before, label: t("col_released") },
    { cls: "local", m: local, label: t("col_local") },
  ].map((k) => ({ ...k, fpr: 1 - k.m.specificity, tpr: k.m.sensitivity })).filter((k) => isNum(k.fpr) && isNum(k.tpr));
  const close = marks.length === 2 && Math.abs(rocY(marks[0].tpr) - rocY(marks[1].tpr)) < 16 &&
    Math.abs(rocX(marks[0].fpr) - rocX(marks[1].fpr)) < 130;
  for (const k of marks) {
    const [sLo, sHi] = k.m.sensitivity_ci95 || [];
    const [pLo, pHi] = k.m.specificity_ci95 || [];
    const x = r2(rocX(k.fpr));
    const y = r2(rocY(k.tpr));
    if (isNum(sLo) && isNum(sHi)) svgEl(svg, "line", { class: `ci ${k.cls}`, x1: x, x2: x, y1: r2(rocY(sLo)), y2: r2(rocY(sHi)) });
    if (isNum(pLo) && isNum(pHi)) svgEl(svg, "line", { class: `ci ${k.cls}`, x1: r2(rocX(1 - pHi)), x2: r2(rocX(1 - pLo)), y1: y, y2: y });
  }
  marks.forEach((m, i) => {
    const x = rocX(m.fpr);
    const y = rocY(m.tpr);
    svgEl(svg, "circle", { class: `pt ${m.cls}`, cx: r2(x), cy: r2(y), r: 5 });
    const left = m.fpr > 0.5;
    const below = close && i === 0;
    svgEl(svg, "text", {
      class: "pt-label", x: r2(left ? x - 9 : x + 9), y: r2(below ? y + 17 : y - 8),
      "text-anchor": left ? "end" : "start",
    }, m.label);
  });
  svgEl(svg, "circle", { class: "focus", r: 4.5, cx: -20, cy: -20, visibility: "hidden" });
  svgEl(svg, "rect", { class: "hit", x: 0, y: 0, width: ROC.W, height: ROC.H });
}

function showRocPoint(index) {
  const roc = calib.view?.roc;
  if (!roc) return;
  const i = Math.max(0, Math.min(roc.fpr.length - 1, index));
  calib.rocIndex = i;
  const svg = $("#res-roc");
  const x = rocX(roc.fpr[i]);
  const y = rocY(roc.tpr[i]);
  const focus = svg.querySelector(".focus");
  focus.setAttribute("cx", x.toFixed(2));
  focus.setAttribute("cy", y.toFixed(2));
  focus.setAttribute("visibility", "visible");
  const scale = svg.getBoundingClientRect().width / ROC.W;
  const tip = $("#res-roc-tip");
  const strong = (text) => Object.assign(document.createElement("strong"), { textContent: text });
  tip.replaceChildren(
    strong(pct(roc.tpr[i])), ` ${t("row_sens").toLocaleLowerCase(locale())} · `,
    strong(pct(1 - roc.fpr[i])), ` ${t("row_spec").toLocaleLowerCase(locale())}`,
  );
  tip.style.left = `${x * scale}px`;
  tip.style.top = `${y * scale}px`;
  tip.hidden = false;
}

function hideRocPoint() {
  $("#res-roc-tip").hidden = true;
  $("#res-roc .focus")?.setAttribute("visibility", "hidden");
}

function nearestRocPoint(px, py) {
  const roc = calib.view.roc;
  let best = 0;
  let bestDist = Infinity;
  for (let i = 0; i < roc.fpr.length; i++) {
    const dist = (rocX(roc.fpr[i]) - px) ** 2 + (rocY(roc.tpr[i]) - py) ** 2;
    if (dist < bestDist) [best, bestDist] = [i, dist];
  }
  return best;
}

function bindCalib() {
  const dialog = $("#calib");
  const accept = engine.name === "browser" ? ".png,.jpg,.jpeg,image/png,image/jpeg" : ".png,.jpg,.jpeg,.dcm,image/png,image/jpeg,application/dicom";
  $("#site-open").addEventListener("click", () => openCalib(false));
  $("#site-details").addEventListener("click", () => openCalib(true));
  $("#site-turn-off").addEventListener("click", turnOffSite);
  $("#site-delete").addEventListener("click", deleteSite);
  $("#site-add").addEventListener("click", addMachine);
  $("#site-use").addEventListener("click", () => { if ($("#site-saved-select").value) activateSite($("#site-saved-select").value); });
  $("#site-switch-select").addEventListener("change", (e) => activateSite(e.target.value));
  $("#calib-target").addEventListener("change", renderCalib); // the cases needed depend on it
  const prev = $("#calib-prev");
  prev.addEventListener("input", () => {
    const invalid = Number.isNaN(sitePrevalenceInput());
    if (invalid) prev.setAttribute("aria-invalid", "true");
    else prev.removeAttribute("aria-invalid");
    if (!invalid && calib.error === t("calib_err_prev")) {
      calib.error = "";
      renderCalib();
    }
  });
  $("#calib-close").addEventListener("click", () => dialog.close());
  dialog.addEventListener("close", () => { if (calib.step === "progress") calib.cancel = true; });
  // A file dropped outside the two zones must not navigate away from the page.
  ["dragover", "drop"].forEach((ev) => dialog.addEventListener(ev, (e) => e.preventDefault()));
  document.querySelectorAll(".calib .dropzone").forEach((zone) => {
    const label = Number(zone.dataset.label);
    const input = zone.querySelector("input");
    input.accept = accept;
    input.addEventListener("change", () => { addCalibFiles(label, [...input.files]); input.value = ""; });
    ["dragenter", "dragover"].forEach((ev) => zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.add("drag"); }));
    ["dragleave", "drop"].forEach((ev) => zone.addEventListener(ev, () => zone.classList.remove("drag")));
    zone.addEventListener("drop", (e) => {
      e.preventDefault();
      readDrop(e.dataTransfer).then((files) => addCalibFiles(label, files));
    });
  });
  const folderInput = $("#calib-folder-input");
  document.querySelectorAll("[data-folder]").forEach((b) => b.addEventListener("click", () => {
    calib.folderLabel = Number(b.dataset.folder);
    folderInput.click();
  }));
  folderInput.addEventListener("change", () => { addCalibFiles(calib.folderLabel, [...folderInput.files]); folderInput.value = ""; });
  document.querySelectorAll("[data-clear]").forEach((b) => b.addEventListener("click", () => {
    calib.files[Number(b.dataset.clear)] = [];
    calib.skipped = 0;
    calib.dicom = 0;
    renderCalib();
  }));
  $("#calib-run").addEventListener("click", runCalibration);
  $("#calib-cancel").addEventListener("click", () => { calib.cancel = true; });
  const importInput = $("#calib-import");
  importInput.addEventListener("change", () => { if (importInput.files[0]) importProfile(importInput.files[0]); importInput.value = ""; });
  $("#res-target").addEventListener("change", (e) => {
    if (!calib.view?.fresh || !calib.scores) return;
    $("#calib-target").value = e.target.value;
    fitCalibration();
  });
  $("#res-restart").addEventListener("click", () => { calib.step = "setup"; calib.view = null; renderCalib(); });
  $("#res-download").addEventListener("click", () => calib.view && downloadProfile(calib.view.profile));
  $("#res-apply").addEventListener("click", () => calib.view && useProfile(calib.view.profile));
  const svg = $("#res-roc");
  svg.addEventListener("pointermove", (e) => {
    if (!calib.view?.roc) return;
    const box = svg.getBoundingClientRect();
    const scale = box.width / ROC.W;
    showRocPoint(nearestRocPoint((e.clientX - box.left) / scale, (e.clientY - box.top) / scale));
  });
  svg.addEventListener("pointerleave", () => { if (document.activeElement !== svg) hideRocPoint(); });
  svg.addEventListener("focus", () => {
    if (!calib.view?.roc) return;
    const loc = localMetrics(calib.view.profile);
    showRocPoint(calib.rocIndex >= 0 ? calib.rocIndex
      : nearestRocPoint(rocX(1 - (loc.specificity ?? 0.5)), rocY(loc.sensitivity ?? 0.5)));
  });
  svg.addEventListener("blur", hideRocPoint);
  svg.addEventListener("keydown", (e) => {
    const step = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[e.key];
    if (!step || !calib.view?.roc) return;
    e.preventDefault();
    showRocPoint(calib.rocIndex + step);
  });
}

function toggleTheme() {
  const root = document.documentElement;
  const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark";
  store.set("cxr-theme", root.dataset.theme);
}

/* ------------------------------------------------------------------ init */
function bind() {
  document.querySelectorAll("[data-lang]").forEach((b) => b.addEventListener("click", () => {
    state.lang = b.dataset.lang;
    store.set("cxr-lang", state.lang);
    applyI18n();
  }));
  $("#theme-toggle").addEventListener("click", toggleTheme);
  document.querySelectorAll("[data-mode]").forEach((b) => b.addEventListener("click", () => { state.mode = b.dataset.mode; renderViewer(); }));
  for (const id of ["opacity", "brightness", "contrast"]) {
    $("#" + id).addEventListener("input", (e) => { state[id] = Number(e.target.value); renderViewer(); });
  }
  $("#invert").addEventListener("change", (e) => { state.invert = e.target.checked; renderViewer(); });
  $("#reset-view").addEventListener("click", () => {
    Object.assign(state, { mode: "overlay", opacity: 70, brightness: 100, contrast: 100, invert: false });
    $("#opacity").value = 70; $("#brightness").value = 100; $("#contrast").value = 100; $("#invert").checked = false;
    renderViewer();
  });
  const input = $("#file-input");
  input.addEventListener("change", () => { if (input.files[0]) analyse(input.files[0]); input.value = ""; });
  const dz = $("#dropzone");
  ["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, () => dz.classList.remove("drag")));
  dz.addEventListener("drop", (e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) analyse(f); });
  document.addEventListener("paste", (e) => {
    if ($("#calib").open) return;
    const f = [...(e.clipboardData?.files || [])][0];
    if (f) analyse(f);
  });
  $("#copy-report").addEventListener("click", copyReport);
  $("#print-report").addEventListener("click", () => window.print());
  new ResizeObserver(fitFrames).observe($("#stage"));
  bindCalib();
}

async function init() {
  if (Cal) loadSites();
  $("#calib-site").value = t("calib_site_default");
  bind();
  applyI18n();
  renderViewer();
  state.engineReady = engine
    .init(CONFIG, (progress, got, total) => {
      state.engineStatus = { phase: "loading", progress, got, total };
      renderEngine();
    })
    .then(() => {
      state.engineStatus = { phase: "ready" };
      renderEngine();
    })
    .catch((err) => {
      console.error(err);
      state.engineStatus = { phase: "failed" };
      renderEngine();
      throw Object.assign(new Error(t("model_failed")), { code: "" });
    });
  state.engineReady.catch(() => {});
  const [model, examples] = await Promise.all([
    engine.modelInfo(CONFIG).catch(() => null),
    engine.examples().catch(() => []),
  ]);
  state.model = model;
  state.examples = examples;
  const fits = model && Cal ? state.sites.filter((p) => Cal.fitsModel(p, modelId())) : state.sites;
  if (fits.length < state.sites.length) {
    // Fitted on another model's outputs: never apply them silently.
    state.siteRemoved = state.sites.length - fits.length;
    state.sites = fits;
    if (!fits.includes(state.site)) state.site = null;
    saveSites();
  }
  applyI18n();
  const auto = params.get("example");
  if (auto) {
    const ex = examples.find((e) => e.file === auto) || examples[Number(auto)];
    if (ex) loadSample(ex);
  }
}

init();
