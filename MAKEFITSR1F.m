function llh = debugRLWM(p, K, data, fit_model, isrewarding, repl)
    
    rng(80); 
    llh = MODR1Fllh(p, K, data, fit_model, isrewarding, repl);
    disp(['Params: ', num2str(p), ' -> LLH: ', num2str(llh)]);

end

% 
curr_model = [];
curr_model.name = 'RLWM';
curr_model.pnames = {'alphaRL','stick','rho','forget','betawm','betarl','g','forgetr','thetawm2','thetarl2'};
curr_model.pfixed = [0 0 0 0 0 0 0 0 0 0];
curr_model.fixedvalue = [nan nan nan nan nan nan nan nan nan nan];
curr_model.thetamapping = [1 2 3 4 5 6 7 8 9 10];
% curr_model.pfixed = [0 0 0 1 1 1 1];
% curr_model.fixedvalue = [nan nan nan 0.3 4.7 9.8 0.1];
% curr_model.thetamapping = [1 2 3];
curr_model.pMin = [0 0 0 0 1 1 0 0 0 0];
curr_model.pMax = [1 1 0.7 1 20 20 0.1 1 0.3 0.3];
% curr_model.pMin = [0.1 0.1 0.1];
% curr_model.pMax = [0.96 1 1];
curr_model.interact = 0;
curr_model.value = 1;
curr_model.ID = 'WM0 RL1 r0';

Ms{1} = curr_model;
fit_model = Ms{1};

participants = [1]; % Define participant IDs
blocks = [2];       % Define block numbers

for participant = participants
    for block = blocks

        % Load participant-specific data
        filename = sprintf('lab%d_%d.xlsx', participant, block);
        % filename = sprintf('simulated_data.xlsx');
        expe_data = readmatrix(filename);
        data = expe_data;

        for K = 5
            % Define the objective function
            isrewarding = [1, 0, 0, 1, 1, 0, 1, 0];
            repl = [2, 0, 0, 4, 8, 0, 16, 0];

            myfitfun = @(p) debugRLWM(p, K, data, fit_model, isrewarding, repl);

            % PSO options
            npar = length(curr_model.pMin);

            % Surrogate optimizer bounds must be column vectors
            lb = curr_model.pMin(:);
            ub = curr_model.pMax(:);

            % Surrogate optimizer options
            sur_opts = optimoptions('surrogateopt', ...
            'MaxFunctionEvaluations', 500, ...
            'Display', 'iter', ...
            'PlotFcn', [], ...
            'UseParallel', false);  % Set to true if Parallel Toolbox is available

            % Run Surrogate Optimization
            [best_p, best_fval] = surrogateopt(myfitfun, lb, ub, sur_opts);
            fmin_opts = optimoptions('fmincon', ...
                'Display', 'iter', ...
                'MaxIterations', 300, ...
                'OptimalityTolerance', 1e-6, ...
                'StepTolerance', 1e-8);

            [refined_p, refined_fval] = fmincon(myfitfun, best_p, [], [], [], [], ...
                curr_model.pMin, curr_model.pMax, [], fmin_opts);



            % Store result
            sofar = [best_p, K, best_fval];
            % Store result
            sofar = [refined_p, K, refined_fval];
        end

        %% Store information
        [llh, i] = min(sofar(:, end));
        param = sofar(i(1), 1:end -2);

        ntrials = size(data, 1);

        % Compute AIC, BIC
        AIC = 2 * llh + 2 * (length(param) + 1)
        BIC = 2 * llh + log(ntrials) * (length(param) + 1);
        AIC0 = -2 * log(1 / 3) * ntrials;
        psr2 = (AIC0 - AIC) / AIC0;
        %% Multivariate Sensitivity Analysis
        n_samples = 200;  % number of points in sampling grid
        n_params = length(refined_p);
        param_names = fit_model.pnames(curr_model.thetamapping);  % Only free params
        % 
        % % Latin Hypercube Sampling in normalized space [0,1]
        % lhs_samples = lhsdesign(n_samples, n_params);
        % 
        % % Scale to parameter bounds
        % param_grid = zeros(n_samples, n_params);
        % for j = 1:n_params
        %     lbj = curr_model.pMin(j);
        %     ubj = curr_model.pMax(j);
        %     param_grid(:, j) = lbj + (ubj - lbj) * lhs_samples(:, j);
        % end
        % 
        % % Evaluate LLH at each point
        % llhs = zeros(n_samples, 1);
        % for s = 1:n_samples
        %     llhs(s) = RLWMmod(param_grid(s, :), K, data, fit_model, isrewarding, repl);
        % end
        % 
        % % Optional: normalize LLHs if needed
        % llh_min = min(llhs);
        % llhs_norm = llhs - llh_min;
        % 
        % % Save for plotting
        % Sensitivity.param_grid = param_grid;
        % Sensitivity.llhs = llhs;
        % Sensitivity.llhs_norm = llhs_norm;
        % Sensitivity.param_names = param_names;
        % 
        % save('sensitivity_analysis.mat', 'Sensitivity');
        % % Plot heatmaps for all 2D pairs (first 100 samples for visibility)
        % n_plot = min(100, n_samples);
        % figure;
        % k = 1;
        % for i = 1:n_params
        %     for j = i+1:n_params
        %         subplot(n_params-1, n_params-1, k);
        %         scatter(param_grid(1:n_plot,i), param_grid(1:n_plot,j), 40, llhs_norm(1:n_plot), 'filled');
        %         xlabel(param_names{i}); ylabel(param_names{j});
        %         title(sprintf('LLH by %s and %s', param_names{i}, param_names{j}));
        %         colorbar;
        %         k = k + 1;
        %     end
        % end

        % Store fit measures and best fit params
        fitparams = ones(1,10);
        fitmeasures(1,:) = [-llh AIC BIC psr2 AIC0];
        fitparams(1,:) = param;

        % Store results
        All_Params{1} = fitparams;
        All_fits(:,:,1) = fitmeasures;

        % Save fit results
        % save_filename = sprintf('sim_dta.mat');
        % save(save_filename);
        save_filename = sprintf('tttmodR1FFitRLWM_datasetLab%d_%d', int32(participant), int32(block));
        save(save_filename, 'Ms', 'All_Params', 'All_fits');
    end
end

