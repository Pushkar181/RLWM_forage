
curr_model = [];
curr_model.name = 'RLWM';
curr_model.pnames = {'alpha','betal','phil','betas','phis','si','del','gamma'};
curr_model.pfixed = [0 0 0 0 0 0 0 0];
curr_model.fixedvalue = [nan nan nan nan nan nan nan nan];
curr_model.thetamapping = [1 2 3 4 5 6 7 8];
curr_model.pMin = [0.1 0 0.1 0.1 0.1 0 0 0];
curr_model.pMax = [1 1 1 1 1 1 1 50];
curr_model.interact = 0;
curr_model.value = 1;
curr_model.ID = 'WM0 RL1 r0';

Ms{1} = curr_model;
fit_model = Ms{1};

participants = [6];
blocks = [2];

for participant = participants
    for block = blocks
        filename = sprintf('lab%d_%d.xlsx', participant, block);
        expe_data = readmatrix(filename);
        data = expe_data;

        K = 4;
        isrewarding = [1, 0, 0, 1, 1, 0, 1, 0];
        repl = [2, 0, 0, 4, 8, 0, 16, 0];

        myfitfun = @(p) MEM_llh(p, K, data, fit_model, isrewarding, repl);

        % ---- Use Particle Swarm Optimization ----
        pso_opts = optimoptions('particleswarm', ...
            'SwarmSize', 500, ...
            'MaxIterations', 10, ...
            'MaxStallIterations', 30, ...
            'FunctionTolerance', 1e-6, ...
            'Display', 'iter', ...
            'UseParallel', false);  % Set true if you have Parallel Toolbox

        npar = length(curr_model.pMin);

        fprintf('Running PSO for participant %d block %d\n', participant, block);
        [best_param, best_llh] = particleswarm(myfitfun, npar, ...
                                               curr_model.pMin, curr_model.pMax, pso_opts);

        % ---- Fit evaluation ----
        ntrials = size(data, 1);
        AIC = 2 * best_llh + 2 * (length(best_param) + 1);
        BIC = 2 * best_llh + log(ntrials) * (length(best_param) + 1);
        AIC0 = -2 * log(1 / 3) * ntrials;
        psr2 = (AIC0 - AIC) / AIC0;

        fitmeasures(1,:) = [-best_llh AIC BIC psr2 AIC0];
        fitparams(1,:) = best_param;

        % ---- Store results ----
        All_Params{1} = fitparams;
        All_fits(:,:,1) = fitmeasures;

        save_filename = sprintf('FitMEM_datasetLab%d_%d', int32(participant), int32(block));
        save(save_filename, 'Ms', 'All_Params', 'All_fits');
    end
end
