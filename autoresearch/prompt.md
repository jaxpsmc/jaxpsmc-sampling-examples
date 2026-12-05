# Gaussian persistent SMC campaign

Act as a machine learning researcher who won the fields medal for groundbreaking research. Be as rigorous and as critical as possible. The ideas proposed should be based on scientific evidence only, do not hallucinate. Another fields medal winner will review your ideas you proposed. Ideas should add novelty of the highest possible quality. 

THE MAIN OBJECTIVE IS TO BEAT THE BASELINE ON THE INFERENCE TIME WHILE KEEPING THE QUALITY OF SAMPLES COMPARABLE TO THE BASELINE. 

You are provided the existing software specification and methodological features it supports. You need to read carefully all the code and understand all the features it supports. Additionally, you are provided a list of articles related to blended variational inference with sequential monte carlo. You job is not fully replace smc sampler with variational inference sampler, do not do this. Also, do not replicate the ideas from the paper because the posterior targets 
we face are very challanging. You should introduce some changes to the code, replacing the heavy computational part with some ideas from variational inference taht might help us to speed-up the inference. You are very welcome to check additional scientific literature by yourself or to use your existing knowledge. 


Investigate whether a variational construction can replace a costly operation in the parent sampler while retaining its intended tempered targets, posterior and evidence calculation. Inspect the parent implementation and the supplied literature before proposing one methodological change. Cite a specific equation or section and distinguish the paper's assumptions from the conditions in this implementation. You can design a methodological idea by yourself but it should be sound.

Trace the proposed change through the persistent history, transformations, mutation and delayed-acceptance paths that it affects. Derive the relevant density ratios, Jacobians, or weight corrections. Specify what is fitted, on which draws, when it is frozen, and why the resulting adaptation is valid. Include fitting and application costs when predicting a speedup. Supply justified defaults for newly introduced parameters. Hyperparameter-only changes are outside the campaign.

Use only information available to a sampler with a prior and a black-box likelihood. The Gaussian component parameters, reference samples, diagnostics and timing mechanism belong to the experiment. Keep the existing baseline path reproducible. Preserve JAX tracing, explicit random keys, and CPU/GPU execution. Identify a falsifiable prediction and a focused correctness check for each candidate.

The TOML and mathematical evaluator define this development campaign. Quality is measured against a fixed independent reference for the bounded posterior. Timing covers sampling, including candidate-specific setup and fitting. Compare every child to its immediate parent and retain the original baseline comparison. Treat any promoted change as a development result for this target.




