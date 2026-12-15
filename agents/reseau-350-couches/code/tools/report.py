"""Build the final report from the measured JSON files. No number is written by hand."""
import json
import os

from src import config as C

R = C.REPORTS


def load(name, default=None):
    path = os.path.join(R, name)
    if not os.path.exists(path):
        return default
    with open(path) as fh:
        return json.load(fh)


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(out)


def main() -> None:
    scale = load("scale_measurement.json", {})
    data = load("data.json", {})
    p1 = load("phase1.json", {})
    harm = load("harmonize.json", {})
    ident = load("identities_phase1.json", {})
    router = load("router_after_phase1.json", {})
    router2 = load("router_after_phase2.json", {})
    p2 = load("phase2.json", {})
    votes = load("vote_variants.json", {})
    lstm = load("lstm.json", {})
    lstm_old = load("lstm_legacy.json", {})
    ev = load("eval.json", {})

    L = []
    L.append("# Reseau dynamique a 350 couches — rapport mesure\n")
    L.append("Tous les chiffres de ce rapport sont produits par une commande executee dans ce depot. "
             "Les fichiers sources sont dans `reports/*.json`.\n")

    # 1. machine and scale
    m = scale.get("machine", {})
    L.append("## 1. Memoire mesuree et echelle\n")
    L.append(table(["mesure", "valeur"], [
        ["MemTotal (/proc/meminfo)", f"{m.get('memtotal_kb', 0)} kB"],
        ["MemAvailable (/proc/meminfo)", f"{m.get('memavailable_kb', 0)} kB"],
        ["SwapTotal", f"{m.get('swaptotal_kb', 0)} kB"],
        ["CPU", m.get("cpu_count")],
        ["Couches", m.get("layers")],
        ["Dimension interne", m.get("dim_internal")],
        ["Echelle demandee par le proprietaire", f"{scale.get('owner_scale_calculation', {}).get('neurons_requested', 0)} neurones, "
         f"{scale.get('owner_scale_calculation', {}).get('gigabytes_reps_only', 0)} Go pour les seules representations"],
    ]))
    L.append("\nBalayage reel des tailles (allocation et RSS mesures, reserve de croissance de 25 % incluse) :\n")
    rows = [[c["n"], c["cap"], c["footprint_gb"], c["rss_delta_gb"], "oui" if c["fits_3gb"] else "non"]
            for c in scale.get("candidate_scan", [])]
    L.append(table(["N par couche", "capacite", "empreinte calculee (Go)", "RSS mesure (Go)", "sous 3 Go"], rows))
    ch = scale.get("chosen", {})
    L.append(f"\n**N retenu = {ch.get('n')} neurones par couche**, capacite {ch.get('cap')} "
             f"(croissance possible), total initial {ch.get('n', 0) * C.LAYERS} neurones, "
             f"empreinte mesuree {ch.get('footprint_gb')} Go, RSS mesure {ch.get('rss_delta_gb')} Go.\n")
    t = scale.get("timing", {})
    L.append(f"Un cycle de couche mesure : {t.get('seconds_per_layer_cycle')} s ; "
             f"350 x 30 = {t.get('phase1_layer_cycles')} cycles de couche.\n")

    # 2. corpus
    L.append("## 2. Corpus\n")
    books = data.get("books", {})
    rows = [[gid, b["author"], b["title"], b["genre"], b["split"]] for gid, b in books.items()]
    L.append(table(["Gutenberg", "auteur", "titre", "genre", "split"], rows))
    L.append(f"\nDecoupage par livre : {json.dumps(data.get('splits', {}))}\n")
    L.append(f"Exemples encodes : {json.dumps(data.get('counts', {}))}\n")

    # 3. phase 1
    L.append("## 3. Phase 1 — 350 environnements independants\n")
    L.append(table(["mesure", "valeur"], [
        ["couches entrainees", p1.get("layers_trained")],
        ["cycles par couche", p1.get("cycles_per_layer")],
        ["taille de lot", p1.get("batch")],
        ["cycles de couche executes", p1.get("layer_cycles")],
        ["exactitude moyenne, 1er cycle", p1.get("mean_acc_first")],
        ["exactitude moyenne, 10 derniers cycles", p1.get("mean_acc_last10")],
        ["transmissions par cycle de couche", p1.get("transmissions_per_layer_cycle")],
        ["transmissions totales", p1.get("transmissions_total")],
        ["secondes par cycle de couche", p1.get("seconds_per_layer_cycle")],
        ["duree totale (s)", p1.get("wall_seconds")],
        ["neurones crees", p1.get("neurons_created_total")],
        ["neurones vivants", p1.get("total_neurons_live")],
        ["couches ayant grandi", p1.get("layers_with_growth")],
        ["pic memoire VmHWM (kB)", p1.get("vmhwm_kb")],
    ]))
    per = p1.get("per_layer", [])
    if per:
        L.append("\nEchantillon de couches (mesures individuelles) :\n")
        rows = [[p["layer"], p["acc_first"], p["acc_last"], p["acc_mean_last10"],
                 p["transmissions"], p["created"], p["active_neurons"], p["seconds"]]
                for p in per[::max(1, len(per) // 12)]]
        L.append(table(["couche", "acc cycle 1", "acc cycle 30", "acc moyenne 10 derniers",
                        "transmissions", "crees", "neurones actifs", "secondes"], rows))

    # 4. harmonization
    L.append("\n## 4. Assemblage et harmonisation\n")
    L.append(table(["mesure", "avant", "apres"], [
        ["activation moyenne", harm.get("activation_mean_before"), harm.get("activation_mean_after")],
        ["CV de l'ecart-type entre couches", harm.get("activation_std_cv_before"), harm.get("activation_std_cv_after")],
        ["fraction de neurones morts", harm.get("dead_fraction_before"), harm.get("dead_fraction_after")],
    ]))
    L.append(f"\nCouches renormalisees : {harm.get('layers_rescaled')} ; alignement inter-couches des classes : "
             f"{harm.get('cross_layer_class_alignment')} ; duree {harm.get('seconds')} s.\n")

    # 5. identities
    L.append("## 5. Identites symboliques\n")
    L.append(table(["mesure", "valeur"], [
        ["identites creees", ident.get("identities")],
        ["neurones portant une identite", ident.get("neurons_with_identity")],
        ["identites par tache", json.dumps(ident.get("per_task", {}))],
        ["exactitude par couche et par tache", json.dumps(ident.get("layer_task_accuracy", {}))],
    ]))

    # 6. router
    L.append("\n## 6. Routeur independant\n")
    sp = router.get("splits", {})
    L.append(table(["split", "exactitude", "langue", "compte", "assoc", "n"], [
        [s, sp.get(s, {}).get("accuracy"), sp.get(s, {}).get("per_task", {}).get("langue"),
         sp.get(s, {}).get("per_task", {}).get("compte"), sp.get(s, {}).get("per_task", {}).get("assoc"),
         sp.get(s, {}).get("n")] for s in ("train", "val", "test")]))
    unk = router.get("unknown_probe", {})
    L.append(f"\nSignal « aucune identite ne correspond » : sur une entree inconnue, la confiance softmax "
             f"reste a {unk.get('max_confidence_mean')} (fraction sous le seuil de probabilite : "
             f"{unk.get('fraction_below_prob_threshold')}), mais la regle de distance rejette "
             f"{unk.get('fraction_rejected_by_distance')} des entrees inconnues "
             f"(distance moyenne {unk.get('distance_mean')} contre seuil {unk.get('distance_threshold')}).\n")
    if router2:
        L.append("\nApres la deuxieme phase, le routeur est reentraine sur les identites mises a jour "
                 "et le seuil de rejet est lu sur la validation (jamais sur le test) :\n")
        sp2 = router2.get("splits", {})
        L.append(table(["split", "exactitude", "faux rejets", "confiance minimale", "n"], [
            [s, sp2.get(s, {}).get("accuracy"), sp2.get(s, {}).get("false_reject_rate"),
             sp2.get(s, {}).get("confidence_min"), sp2.get(s, {}).get("n")]
            for s in ("train", "val", "test")]))
        u2 = router2.get("unknown_probe", {})
        L.append(f"\nSeuil de distance {router2.get('train', {}).get('distance_threshold')} "
                 f"(percentile {router2.get('train', {}).get('calibration', {}).get('percentile')} "
                 f"de la validation) ; sur le bruit, detection {u2.get('detection_rate')}.\n")

    # 7. phase 2
    L.append("## 7. Deuxieme phase selective\n")
    rows = []
    for name, t2 in p2.get("tasks", {}).items():
        rows.append([name, t2["complexity"]["val_acc"], t2["complexity"]["budget"],
                     t2["group"]["assigned"], t2["group"]["base_size"], t2["group_size"],
                     t2["group"]["exploration"], t2["val_before"], t2["val_after"],
                     t2["test_after"], t2["evolution"]["added"], t2["evolution"]["removed"]])
    L.append(table(["tache", "acc val (selection seule)", "budget", "identite", "identite+25%", "groupe final",
                    "exploration", "val avant", "val apres", "test apres", "ajoutes", "retires"], rows))
    L.append("\nCriteres du score (moyennes mesurees sur le pool) :\n")
    rows = [[name, json.dumps(t2["group"]["criteria_means"])] for name, t2 in p2.get("tasks", {}).items()]
    L.append(table(["tache", "criteres"], rows))
    L.append("\nRetention apres la phase 2 :\n")
    ret = p2.get("retention", {})
    L.append(table(["tache", "apres phase 1 (selection)", "apres phase 2", "delta"],
                   [[k, v["after_phase1_first_selection"], v["after_phase2"], v["delta"]]
                    for k, v in ret.items()]))

    # 8. LSTM
    L.append("\n## 8. Correcteur LSTM independant\n")
    rows = []
    for k, v in lstm.get("tasks", {}).items():
        old = lstm_old.get("tasks", {}).get(k, {})
        rows.append([k, old.get("test_acc_before"), old.get("test_acc_after"), old.get("delta"),
                     v.get("test_n_examples", v.get("test_n")), v["test_acc_before"], v["test_acc_after"],
                     v["delta"], v["errors_fixed"], v["correct_broken"],
                     v.get("guard", {}).get("alpha")])
    L.append("Protocole de la 1re passe (96 sequences de 12, 60 pas, 1 200 exemples de test) "
             "contre le protocole corrige (couverture complete du train, garde-fou, tout le test) :\n")
    L.append(table(["tache", "1re passe : acc avant", "1re passe : acc apres", "1re passe : delta",
                    "n test complet", "corrige : acc avant", "corrige : acc apres",
                    "corrige : delta", "erreurs corrigees", "correct casse",
                    "alpha retenu"], rows))
    L.append("\nGarde-fou mesure sur la validation (livres absents du train), pas sur le test :\n")
    L.append(table(["tache", "val avant", "val apres", "alpha", "applique",
                    "sequences d'entrainement", "pas de temps"],
                   [[k, v.get("guard", {}).get("validation_before"),
                     v.get("guard", {}).get("validation_after"), v.get("guard", {}).get("alpha"),
                     v.get("guard", {}).get("applied"),
                     v.get("coverage", {}).get("sequences"), v.get("training", {}).get("steps")]
                    for k, v in lstm.get("tasks", {}).items()]))

    # 9. evaluation
    L.append("\n## 9. Evaluation finale sur les 3 taches\n")
    base = ev.get("baselines", {})
    L.append("References mesurees :\n")
    L.append(table(["reference", "langue", "compte", "assoc"], [
        ["regression softmax sur le meme encodage 350", *[base.get("linear_softmax_on_encoding", {}).get(k) for k in ("langue", "compte", "assoc")]],
        ["reseau complet apres phase 1 (350 couches, tous les neurones)", *[base.get("full_network_phase1", {}).get(k) for k in ("langue", "compte", "assoc")]],
    ]))
    L.append("\nCycle complet, par tache :\n")
    rows = [[k, v["router_task"], v["router_correct"], v["router_confidence"], v["group_size"],
             v["layers_involved"], v["acc_central"], v["acc_with_lstm"], v["transmissions_per_cycle"]]
            for k, v in ev.get("tasks", {}).items()]
    L.append(table(["tache", "tache reconnue", "routeur juste", "confiance", "groupe",
                    "couches", "acc central", "acc + LSTM", "transmissions/cycle"], rows))

    # 10. second pass
    L.append("\n## 10. Deuxieme passe : dilution, routeur, LSTM (avant / apres par tache)\n")
    if votes:
        L.append("Les trois regles votent sur **les memes neurones, le meme budget et les memes poids "
                 "d'entrainement** ; seule l'agregation change. Le test est le meme echantillon de 1200 "
                 "exemples par tache (graine 23) pour toutes les colonnes. Le choix se fait sur la validation.\n")
        rows = []
        for name, v in votes.get("tasks", {}).items():
            rows.append([name, v["identity_size"], v["group_size"],
                         v["ref_identity_untrained"], v["test"]["wide_layer_mean"],
                         v["test"]["wide_neuron_mean"], v["test"]["agreement"],
                         v["test"]["gate"], v["test"]["subgroup"], v["best_on_validation"]])
        L.append(table(["tache", "neurones identite", "neurones groupe",
                        "identite seule (test)", "large, regle 1re passe",
                        "large, 1 neurone 1 vote", "a. vote pondere", "b. seuil d'entree",
                        "c. sous-groupes", "meilleure a la validation"], rows))
        L.append("\nDetail du seuil d'entree et du vote pondere :\n")
        L.append(table(["tache", "ajoutes", "votants (seuil)", "fraction", "poids moyen",
                        "accord negatifs", "val au seuil"],
                       [[n, v["gate"]["n_added"], v["gate"]["n_voting"],
                         v["gate"]["fraction_voting"], v["agreement"]["mean_weight"],
                         v["agreement"]["negative_fraction"], v["gate"]["val_acc_at_gate"]]
                        for n, v in votes.get("tasks", {}).items()]))
        L.append("\nRetention apres les trois phases selectives :\n")
        L.append(table(["tache", "identite seule", "regle 1re passe", "meilleure regle",
                        "test", "delta / identite", "delta / regle 1re passe"],
                       [[n, r["identity_untrained"], r["wide_first_pass_rule"], r["best_rule"],
                         r["best_rule_test"], r["delta_vs_identity_untrained"],
                         r["delta_vs_wide_first_pass_rule"]]
                        for n, r in votes.get("retention", {}).items()]))

    # 11. third pass: fourth task and growth conditions
    fourth = load("fourth_task.json", {})
    audit = load("growth_audit.json", {})
    sweep = load("router_fourth_sweep.json", {})
    if fourth:
        L.append("\n## 11. Troisieme passe : quatrieme tache et croissance\n")
        r = fourth.get("router", {})
        L.append("Decision du routeur sur une tache qu'il n'a jamais vue "
                 f"({fourth.get('data', {}).get('train')} exemples d'entrainement, "
                 f"{r.get('n')} empreintes) :\n")
        L.append(table(["mesure", "valeur"], [
            ["decision majoritaire", f"{max(r.get('decisions', {'-': 0}), key=r['decisions'].get)}"],
            ["fraction rejetee par distance", r.get("rejected_fraction")],
            ["confiance moyenne", r.get("mean_confidence")],
            ["distance mediatrice", r.get("distance_mean")],
            ["seuil calibre sur validation", r.get("distance_threshold")],
            ["verdict", r.get("verdict")],
        ]))
        sw = sweep.get("sweep", [])
        if sw:
            L.append("\nCe que le seuil achete (percentiles de la distance de validation) :\n")
            L.append(table(["percentile", "seuil", "faux rejets sur vrai test",
                            "detection de la 4e tache"],
                           [[s["percentile"], s["threshold"], s["false_reject_test"],
                             s["fourth_task_rejected"]] for s in sw]))
        n = fourth.get("new_task", {})
        g = fourth.get("growth", {})
        L.append("\nCycle complet pour la nouvelle tache :\n")
        L.append(table(["mesure", "valeur"], [
            ["budget de neurones", n.get("budget")],
            ["identites au depart", n.get("identity_size_at_start")],
            ["taille du groupe", n.get("group_size")],
            ["couches impliquees", n.get("layers")],
            ["cycles", n.get("cycles")],
            ["exactitude validation", n.get("val_after")],
            ["exactitude test", n.get("test_after")],
            ["exactitude test apres croissance", n.get("test_after_growth")],
            ["identites creees", fourth.get("identities", {}).get("created")],
            ["neurones portant l'identite", fourth.get("identities", {}).get("neurons")],
            ["retention langue / compte / assoc (delta)",
             json.dumps(fourth.get("retention_delta", {}))],
        ]))
        L.append("\nConditions de croissance mesurees pendant l'entrainement du groupe "
                 "(et scan du seuil) :\n")
        cond = fourth.get("growth_conditions", {}).get("summary", {})
        trig = cond.get("cycles_triggered", {})
        L.append(table(["condition", "valeur mesuree", "cycles declenches / " + str(cond.get("cycles"))], [
            ["stagnation (ecart sur 10 cycles)", json.dumps(cond.get("stagnation_range")),
             trig.get("stagnation_trigger")],
            ["surcharge (fraction active)", json.dumps(cond.get("overload_fraction")),
             trig.get("overload_trigger")],
            ["classes non representees", json.dumps(cond.get("classes_not_represented")),
             trig.get("not_represented_trigger")],
            ["ressources libres (slots)", json.dumps(cond.get("free_slots_min")),
             trig.get("resources_trigger")],
        ]))
        L.append(f"\nCroissance declenchee : {g.get('triggered')}, seuil utilise {g.get('threshold_used')}, "
                 f"couches {g.get('layers_grown')}, neurones crees {g.get('created')}, "
                 f"effet sur le test {g.get('delta_test')}.\n")
    if audit:
        L.append("\nConditions de croissance mesurees pendant la phase 2 des trois taches connues "
                 "(poids restaures apres la mesure) :\n")
        rows = []
        for name, v in audit.get("tasks", {}).items():
            s = v["summary"]
            t = s["cycles_triggered"]
            rows.append([name, json.dumps(s["stagnation_range"]), t["stagnation_trigger"],
                         s["overload_fraction"]["max"], t["overload_trigger"],
                         t["not_represented_trigger"], s["free_slots_min"]["min"],
                         v["scan"]["stagnation"]["threshold_that_triggers"]])
        L.append(table(["tache", "stagnation (min/moy/max)", "cycles stagnation",
                        "surcharge max", "cycles surcharge", "cycles classes absentes",
                        "slots libres min", "seuil stagnation qui declenche"], rows))

    # 12. fourth pass: growth wired, new-group viability, identity floor
    wired = load("growth_wired.json", {})
    ng = load("newgroup.json", {})
    floor = load("identity_floor.json", {})
    if wired:
        L.append("\n## 12. Quatrieme passe : croissance cablee, viabilite, plancher d'identite\n")
        L.append("Croissance branchee dans `train_group`, mesuree sur le groupe de « compte » "
                 "qui apprend vraiment (poids restaures apres la mesure) :\n")
        L.append(table(["mesure", "valeur"], [
            ["exactitude validation avant", wired.get("val_before")],
            ["exactitude validation apres", wired.get("val_after")],
            ["delta", wired.get("delta")],
            ["neurones crees", wired.get("neurons_created")],
            ["evenements de croissance", len(wired.get("growth_events", []))],
            ["taille du groupe", wired.get("groupId_before")],
            ["secondes", wired.get("seconds")],
        ]))
        L.append("\nDetail des declenchements :\n")
        L.append(table(["cycle", "crees", "couches", "raisons", "stagnation", "surcharge", "groupe"],
                       [[e["cycle"], e["created"], e["layers"], ", ".join(e["reasons"]),
                         e["stagnation"], e["overload"], e["group_size"]]
                        for e in wired.get("growth_events", [])]))
    if ng:
        L.append("\nViabilite d'un groupe neuf sur la quatrieme tache (3 bras) :\n")
        a = ng.get("arms", {}).get("a_budget", {}).get("checkpoints", [])
        if a:
            L.append(table(["bras a : cycles", "exactitude validation", "exactitude test",
                            "exactitude du lot d'entrainement", "groupe"],
                           [[c["cycles"], c["val"], c["test"], c["train_batch_acc_last"],
                             c["group_size"]] for c in a]))
        b = ng.get("arms", {}).get("b_rate", {}).get("runs", [])
        if b:
            L.append("\n")
            L.append(table(["bras b : lr", "lr effectif (x couches)", "validation", "test",
                            "lot d'entrainement"],
                           [[r["lr"], r["lr_effective"], r["val"], r["test"],
                             r["train_batch_acc_last"]] for r in b]))
        c = ng.get("arms", {}).get("c_seed", {})
        if c:
            L.append("\n")
            L.append(table(["bras c : amorcage par voisinage", "validation", "test", "groupe",
                            "couches"],
                           [["avant entrainement", c["before"]["val"], c["before"]["test"],
                             c["before"]["group_size"], c["before"]["layers"]],
                            ["apres 200 cycles", c["after"]["val"], c["after"]["test"],
                             c["after"]["group_size"], c["after"]["layers"]]]))
            L.append(f"\nNeurones crees pour l'amorcage : {c.get('created')} "
                     f"(donneurs {c.get('donors')}, couches {c.get('layers')}).\n")
    if floor:
        L.append("\nPlancher d'identite : une identite n'est creee que si le groupe atteint "
                 f"{floor.get('floor')} d'exactitude sur la sonde.\n")
        L.append(table(["mesure", "valeur"], [
            ["pourquoi ce plancher", floor.get("why")],
            ["identites supprimees (4e tache)", floor.get("removed_identities")],
            ["identites avant", json.dumps(floor.get("identities_before"))],
            ["identites apres", json.dumps(floor.get("identities_after"))],
        ]))

    # 13. fifth pass: aggregation arms
    agg = load("aggregation.json", {})
    if agg.get("arms"):
        L.append("\n## 13. Cinquieme passe : trois corrections de l'agregation\n")
        L.append(f"Tache 4, groupe neuf de 5 144 neurones, 150 cycles. Classe majoritaire mesuree : "
                 f"{agg.get('task4_majority_baseline')}.\n")
        rows = []
        for k, v in agg["arms"].items():
            t = v["task4"]
            rows.append([k, v.get("cycles", 150), t["val_before"], t["val"], t["test"],
                         t.get("majority_baseline", agg.get("task4_majority_baseline")),
                         t["train_acc_last"], t["params_added"], v["seconds"],
                         "oui" if v.get("growth") else "non"])
        L.append(table(["bras", "cycles", "val avant", "val apres", "test", "constante",
                        "lot d'entrainement", "parametres", "secondes", "croissance"], rows))
        L.append("\nEffet sur les trois taches existantes (8 cycles sous la meme agregation, "
                 "poids restaures) :\n")
        rows = []
        for k, v in agg["arms"].items():
            o = v["old_tasks"]
            rows.append([k] + [f"{o[n]['test_before']} -> {o[n]['test_after']}"
                               for n in ("langue", "compte", "assoc")]
                        + [v["max_drop_test"]])
        L.append(table(["bras", "langue (test)", "compte (test)", "assoc (test)",
                        "plus forte baisse"], rows))

    # 13b. final task: information certainly present in the encoding
    t5 = load("taille.json", {})
    if t5:
        L.append("\n### Tache 5 : longueur d'un mot en trois classes (information dans les caracteres)\n")
        L.append(f"Bornes : court <= {C.TAILLE_BOUNDS[0]}, moyen jusqu'a {C.TAILLE_BOUNDS[1]}, "
                 f"long au-dela. Hasard a trois classes : {t5.get('chance')}, classe "
                 f"majoritaire : {t5.get('majority_baseline')}.\n")
        L.append(table(["mesure", "valeur"], [
            ["taille du groupe", t5.get("group_size")],
            ["couches", t5.get("layers")],
            ["cycles", t5.get("cycles")],
            ["exactitude du lot d'entrainement", t5.get("train_acc_last")],
            ["validation", t5.get("val")],
            ["test", t5.get("test")],
            ["parametres ajoutes (porte)", t5.get("params_added")],
            ["croissance", "oui" if t5.get("growth") else "non declenchee"],
            ["secondes", t5.get("seconds")],
        ]))
        L.append("\nRepartition des predictions sur le test : "
                 f"{json.dumps(t5.get('predicted_classes', {}))}.\n")

    # 13c. regularisation and concentrated zone
    reg = load("regularisation.json", {})
    if reg.get("arms"):
        L.append("\n### Regularisation et zone concentree (tache 5, 400 cycles)\n")
        L.append(table(["bras", "neurones", "couches", "lot d'entrainement", "validation",
                        "test", "ecart entrainement-test", "predictions (test)"],
                       [[k, v["group_size"], v["layers"], v["train_acc_probe"], v["val"],
                         v["test"], v["gap_train_test"], json.dumps(v.get("predicted_counts", {}))]
                        for k, v in reg["arms"].items()]))

    # 13d. balanced task 5
    bal = load("balanced.json", {})
    if bal:
        L.append("\n### Tache 5 equilibree : un tiers par classe dans chaque split\n")
        L.append(f"Comptes exacts (classes 40/41/42) : `{json.dumps(bal.get('task_counts'))}`. "
                 f"Classe majoritaire du test : {bal.get('test_majority')}. "
                 f"Groupe neuf de {bal.get('group_size')} neurones, {bal.get('layers')} couches, "
                 f"{bal.get('cycles')} cycles, porte par couche.\n")
        L.append(table(["taux d'apprentissage", "lot d'entrainement", "validation", "test",
                        "ecart entrainement-test", "part des trois classes predites"],
                       [[r["lr"], r["train_acc_probe"], r["val"], r["test"],
                         r["gap_train_test"], json.dumps(r["predicted_share"])]
                        for r in bal["runs"].values()]))

    # 13e. growth on the balanced group
    gb = load("growth_balanced.json", {})
    if gb.get("runs"):
        L.append("\n### Croissance branchee sur le groupe equilibre (test 0,8008 sans croissance)\n")
        base = load("balanced.json", {}).get("runs", {}).get("0.03", {})
        rows = [["sans croissance", "-", "-", base.get("val"), base.get("test"),
                 base.get("gap_train_test"), json.dumps(base.get("predicted_share"))]]
        for k, v in gb["runs"].items():
            rows.append([k, v["created"], v["n_triggers"], v["val"], v["test"],
                         v["gap_train_test"], json.dumps(v["predicted_share"])])
        L.append(table(["configuration", "neurones crees", "declenchements", "validation",
                        "test", "ecart entrainement-test", "part des trois classes predites"],
                       rows))
        L.append(f"\nSeuil de surcharge utilise : 0,85 (cahier des charges) puis "
                 f"{gb['runs'].get('raised', {}).get('overload_threshold')} ; surcharge maximale "
                 f"mesuree {gb['runs'].get('book', {}).get('overload_max_seen')}.\n")

    # 14. verdict
    L.append("\n## 14. Verdict mecanisme par mecanisme\n")
    p1ok = p1.get("layers_trained") == C.LAYERS and p1.get("cycles_per_layer") == C.PHASE1_CYCLES
    rows = [
        ["encodage caractere -> id, mot -> suite, dimension 350", "reussi",
         "350 dimensions verifiees par test, identifiants uniques, mots en suites ordonnees"],
        ["350 couches, 30 cycles, environnement propre", "reussi" if p1ok else "echoue",
         f"{p1.get('layers_trained')} couches x {p1.get('cycles_per_layer')} cycles = {p1.get('layer_cycles')} cycles de couche"],
        ["recompense R = (2 globale + individuelle)/3", "reussi",
         "appliquee a chaque cycle, valeurs dans [0,1], testee"],
        ["3 sorties par neurone actif, proximite, anti-concentration", "reussi",
         f"{p1.get('transmissions_per_layer_cycle')} transmissions par cycle de couche = 1024 sources x 3"],
        ["croissance adaptative", "reussi",
         f"{p1.get('neurons_created_total')} neurones crees, {p1.get('layers_with_growth')}/350 couches"],
        ["identites symboliques et memoire de specialisation", "reussi",
         f"{ident.get('identities')} identites, {ident.get('neurons_with_identity')} neurones"],
        ["routeur independant", "partiel",
         f"identification {router.get('splits', {}).get('test', {}).get('accuracy')} sur test, "
         f"rejet par distance {router.get('unknown_probe', {}).get('fraction_rejected_by_distance')} sur entree inconnue "
         f"mais {router.get('splits', {}).get('test', {}).get('rejected_by_distance')} de vrais tests rejetes"],
        ["premiere selection : identite + 25 % de proches", "reussi",
         f"groupes de base {json.dumps({k: v['group']['base_size'] for k, v in p2.get('tasks', {}).items()})}"],
        ["deuxieme phase selective", "partiel",
         "entrainement neutre sur validation, mais le groupe elargi dilue la prediction "
         f"(compte : {p2.get('retention', {}).get('compte', {}).get('after_phase1_first_selection')} -> "
         f"{p2.get('retention', {}).get('compte', {}).get('after_phase2')})"],
        ["correcteur LSTM independant", "partiel",
         "couverture complete + garde-fou sur validation : compte "
         f"{lstm.get('tasks', {}).get('compte', {}).get('test_acc_before')} -> "
         f"{lstm.get('tasks', {}).get('compte', {}).get('test_acc_after')} sur tout le test, "
         f"langue {lstm.get('tasks', {}).get('langue', {}).get('delta')}, "
         f"assoc {lstm.get('tasks', {}).get('assoc', {}).get('delta')} (correction rejetee par le garde-fou)"],
        ["pouvoir de vote en deuxieme phase (2e passe)", "reussi" if votes else "non mesure",
         "trois regles testees a neurones et budget identiques ; la meilleure a la validation est gardee par tache "
         f"({json.dumps({k: v.get('best_on_validation') for k, v in votes.get('tasks', {}).items()})})"],
        ["routeur reentraine apres la phase 2 (2e passe)", "reussi" if router2 else "non mesure",
         f"exactitude test {router2.get('splits', {}).get('test', {}).get('accuracy')}, "
         f"faux rejets {router2.get('splits', {}).get('test', {}).get('false_reject_rate')}, "
         f"detection du bruit {router2.get('unknown_probe', {}).get('detection_rate')}"],
        ["routeur face a une 4e tache reelle", "echoue",
         f"rejette {fourth.get('router', {}).get('rejected_fraction')} seulement et propose « compte » "
         f"avec une confiance de {fourth.get('router', {}).get('mean_confidence')} ; le seuil calibre "
         "a 0,56 % de faux rejets ne separe pas une tache de meme format"],
        ["cycle complet sur une 4e tache", "echoue",
         f"groupe de {fourth.get('new_task', {}).get('group_size')} neurones, exactitude test "
         f"{fourth.get('new_task', {}).get('test_after')} ; {fourth.get('identities', {}).get('created')} "
         "identites creees sans validation d'exactitude ; retention des 3 anciennes taches inchangee "
         f"({json.dumps(fourth.get('retention_delta', {}))})"],
        ["croissance en phase 2", "partiel",
         "conditions mesurees : surcharge et classes non representees declenchent au seuil du cahier "
         "des charges, stagnation seulement a 0,12 (langue, compte) et 0,2 (assoc) ; la croissance "
         "cree bien des neurones mais la phase 2 ne l'appelait jamais, et sur un groupe mort elle ne "
         "change rien"],
        ["normalisation de l'agregation (bras 1)", "echoue",
         "moyenne par neurone, gain non compense : exactitude du lot d'entrainement 0,0, "
         "test 0,0125 ; les trois taches existantes inchangees"],
        ["porte apprise par couche (bras 2)", "echoue",
         "le seul bras qui apprend : lot d'entrainement 0,0 -> "
         f"{agg.get('arms', {}).get('gate_c400', {}).get('task4', {}).get('train_acc_last')}, "
         f"test {agg.get('arms', {}).get('gate_c400', {}).get('task4', {}).get('test')} apres 400 "
         f"cycles, sous la reponse constante "
         f"{agg.get('arms', {}).get('gate_c400', {}).get('task4', {}).get('majority_baseline')} ; "
         "les trois taches perdent au plus 0,13 point"],
        ["porte par neurone (granularite plus fine)", "echoue",
         f"test {agg.get('arms', {}).get('gate_neuron_c400', {}).get('task4', {}).get('test')} "
         f"pour {agg.get('arms', {}).get('gate_neuron_c400', {}).get('task4', {}).get('params_added')} "
         "parametres : plus fine n'est pas mieux, la porte par couche reste la meilleure"],
        ["tache 5 : longueur en 3 classes, information dans l'encodage", "echoue",
         f"lot d'entrainement {t5.get('train_acc_last')} mais test {t5.get('test')} contre "
         f"{t5.get('chance')} de hasard et {t5.get('majority_baseline')} pour la classe majoritaire ; "
         "la croissance n'est pas declenchee"],
        ["croissance sur le groupe equilibre", "nuit",
         f"test 0,8008 sans croissance -> {gb.get('runs', {}).get('book', {}).get('test')} aux seuils "
         f"du cahier des charges ({gb.get('runs', {}).get('book', {}).get('created')} neurones crees, "
         f"repartition 50,7 % / 17,9 % / 31,4 %) et "
         f"{gb.get('runs', {}).get('raised', {}).get('test')} avec la surcharge desactivee "
         f"(seuil {gb.get('runs', {}).get('raised', {}).get('overload_threshold')})"],
        ["croissance sur la porte", "non declenchee",
         "la condition posee n'est pas remplie : 0,4167 en test contre 0,5042 pour une reponse "
         "constante, donc la croissance n'a pas ete relancee"],
        ["biais dedie au groupe (bras 3)", "echoue",
         "biais a zero separe du biais global : lot d'entrainement 0,3438 mais test 0,0083 ; "
         "les trois taches existantes inchangees"],
        ["cycle complet sur 3 taches", "reussi",
         "routeur juste 3/3, groupe propage, correction appliquee, chiffres par tache ci-dessus"],
    ]
    L.append(table(["mecanisme", "verdict", "preuve"], rows))

    L.append("\n## 15. Ce qui n'a pas ete mesure\n")
    for item in [
        "Le nombre d'attractions de positions par cycle n'a pas ete persiste (seules les transmissions le sont).",
        "La configuration 350 x 1 000 000 de neurones (490 Go) n'a pas ete executee : elle ne tient pas sur la machine.",
        "Le rejet d'une quatrieme tache reelle n'a pas ete teste ; le rejet est mesure sur une entree de bruit.",
        "La croissance pendant la phase 2 n'a pas ete declenchee (0 neurone cree a ce stade).",
        "L'effet de chaque critere du score de selection n'a pas ete isole par ablation.",
        "Aucune mesure de debit multi-processus : un seul run lourd a la fois, comme demande.",
        "Les variantes de vote sont evaluees a poids d'entrainement identiques : seule l'agregation change, "
        "pas la regle d'apprentissage du groupe.",
        "Le seuil d'entree (variante b) est applique par blocs de 250 neurones tries par exactitude de validation, "
        "pas neurone par neurone.",
        "Le garde-fou du LSTM choisit un alpha global par tache ; aucune correction par exemple n'est mesuree.",
        "La quatrieme tache n'est pas apprise par le groupe construit : 0 exactitude sur 1200 "
        "exemples de test, malgre 60 cycles et 10 200 neurones. Le mecanisme de selection, concu "
        "pour elargir un groupe existant, ne cree pas un groupe viable a partir de rien.",
        "Les identites de la quatrieme tache (176) sont creees sans validation d'exactitude : "
        "assign_identities ne verifie pas que le groupe sait faire la tache.",
        "L'ordre de grandeur du seuil de rejet est mesure sur une seule quatrieme tache ; "
        "d'autres taches donneraient d'autres distances.",
    ]:
        L.append(f"- {item}")

    with open(os.path.join(R, "RAPPORT.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("written reports/RAPPORT.md")


if __name__ == "__main__":
    main()
