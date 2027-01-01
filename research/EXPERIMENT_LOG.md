# Evidence ledger

|Objective|Configuration and status|Observation and interpretation|Next step|
|---|---|---|---|
|Check baseline execution|CPU, seed 42, tiny tensors and generated two-class images, cached AlexNet, one epoch, complete|Pilot skipped test inference. Final fixture UCB and gamma one agreed. Six automated cases passed. Fixture rankings coincide, so this checks wiring only.|Repeat after dependency changes.|
|Real Car reproduction|Preflight blocked|No matched image folders and scores_car_accidents in checkout. No real metrics or runtime. Published numerical reproduction pending.|Obtain trusted bundle and confirm split provenance.|
|Measure reversal response|43b7452, SD 4, seeds 1–20, 6 policies, 120 completed runs|UCB post-change optimal 17.3%, .90 reached 84.5%. Mean delay 41.8 vs 5.05 epochs, switches 3.5 vs 11.9. Gamma one traces agree.|Check noise dependence.|
|Stress noise|07a710e, SD 0 and 8, same grid, 240 completed runs|Highest observed fraction at .95 for zero noise (94%), .80 for SD 8 (74.8%). At SD 8, .99 reached 26.8% vs UCB 29%. Zero-noise repeats are identical.|Avoid selecting a classification gamma from simulation.|

Archives contain completed runs only. During analysis an early archive count assertion caught an unfinished noise batch. Rebuilt after both commands exited and verified the full seed grid. No image claims follow from these simulations.
