import json, sys, numpy as np
for name in sys.argv[1:]:
    f = json.load(open(f"results_v5/runs/{name}/final.json", encoding="utf-8"))
    d = f["describe"]
    print("==", name, "best step", f["best_step"], "val", round(f["val_nb"]["spec_rmse"], 4), round(f["val_nb"]["map_rmse"], 4), "| grad med", round(f["grad"]["median"], 1), ">1e3", f["grad"]["frac_gt_1e3"], "| s/step", round(f["sec_per_step"], 2), "| min", round(f["minutes"], 1), "| mem", round(f["peak_mem_gb"], 1))
    if "val_nb_routes" in f:
        print("routes alone", [(round(r["spec_rmse"], 4), round(r["map_rmse"], 4)) for r in f["val_nb_routes"]])
    print("chaos", {k: (np.round(v, 2).tolist() if isinstance(v, list) else round(v, 2)) for k, v in f["chaos"].items()})
    if d.get("route_weights"):
        print("weights R1", np.round(d["route_weights"][0], 3).tolist()); print("weights R2", np.round(d["route_weights"][1], 3).tolist()); print("weights R3", np.round(d["route_weights"][2], 3).tolist())
        if d.get("gates"):
            for r in range(3): print("gates R%d" % (r + 1), np.round(d["gates"][r], 2).tolist())
        print("dl (K, delta, c_rms)", [(x["K"], round(x["delta"], 4), round(x["c_rms_rad_per_km"], 2)) for x in d["dl"]])
        c = np.asarray(f["cons_vs_z"])
        print("cons R1-R3", np.round(c[:, 0], 2).tolist()); print("cons R2-R3", np.round(c[:, 1], 2).tolist())
    for r in f["del_profile"]: print("DEL K", r["K"], "eff", round(r["eff"]["total"], 4), "plain", round(r["plain"]["total"], 4))
    if d.get("kick_db"): print("split", d["split_bounds"], "kick", np.round(d["kick_db"], 1).tolist())
    print("learned", {k: round(v, 3) for k, v in d["learned"].items() if k in ("gP0", "noise_db", "seed_db", "pump_jitter", "det_fwhm", "det_noise")})
