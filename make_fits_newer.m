% curr_model = [];
% curr_model.name = 'RLWM';
% curr_model.pnames = {'alpha','stick','rho','forget','epsilon','beta','K'};
% curr_model.pfixed = [0 0 0 0 0 0];
% curr_model.fixedvalue = [nan nan nan nan nan nan];
% curr_model.thetamapping = [1 2 3 4 5 6 7];
% % curr_model.pMin = [0 0.1 0.1 0.43 0 0 0.4];
% % curr_model.pMax = [0 0.1 0.1 0.43 1 1 0.4];3333
% curr_model.pMin = [0.1 -0.5 0.3 0.1 0 5 3];
% curr_model.pMax = [1 0.5 0.7 0.5 1 15 5];
% curr_model.interact = 0;
% curr_model.value = 1;
% curr_model.ID = 'WM0 RL1 r0';
% Ms{1} = curr_model;
% 
% niter =500;
% fit_model = Ms{1};
% participants = [6]; % Define participant IDs
% blocks = [2]; % Define block numbers
% 
% for participant = participants
%     for block = blocks
% 
%         filename = sprintf('lab%d_%d.xlsx', participant, block);
%         expe_data = readmatrix(filename);
%         data = expe_data;
% 
%         % Initialize fitting parameters
%         sofar = [];
%       % Load participant-specific data
% 
%         % filename = sprintf('simulated_data.xlsx');
%           j = 0;
%         npar = length(curr_model.pMin);
%         pars = repmat(curr_model.pMin, niter, 1) + rand(niter, npar) .* repmat(curr_model.pMax - curr_model.pMin, niter, 1);
%         myfitfun = @(p) newerRLWM(p, data, fit_model);
% 
%             % Optimization loop
%             for it = 1:niter
%                 participant
%                 it
%                 par = pars(it, :);
%                 j = j + 1;
%                 options = optimoptions('fmincon', ...
%                 'Display', 'off', ...             % or 'iter' to see progress
%     'Algorithm', 'interior-point', ...% safe for box constraints
%     'MaxFunctionEvaluations', 5000, ...
%     'MaxIterations', 1000, ...
%     'OptimalityTolerance', 1e-6, ...
%     'StepTolerance', 1e-5, ...
%     'FiniteDifferenceType', 'forward');  % gradient estimation
% 
%                 [p, fval,exitflag,output,lambda,grad,hessian] = fmincon(myfitfun, par, [], [], [], [], curr_model.pMin, curr_model.pMax, [], options);
%                 sofar(j, :) = [p, fval];
%             end
% 
%         [llh, i] = min(sofar(:, end))
%         param = sofar(i(1), 1:end - 1)
%         ntrials = size(data, 1);;
% 
% 
%         % Compute AIC, BIC
%         AIC = 2 * llh + 2 * (length(param) + 1);
%         BIC = 2 * llh + log(ntrials) * (length(param) + 1);
%         AIC0 = -2 * log(1 / 3) * ntrials;
%         psr2 = (AIC0 - AIC) / AIC0;
% 
%         % Store fit measures and best fit params
%         fitmeasures(1,:) = [-llh AIC BIC psr2 AIC0];
%         fitparams(1,:) = param;
% 
%         % store for the models in a new folder to not overwrite my fits.
%         All_Params{1} = fitparams;
%         All_fits(:,:,1) = fitmeasures;
% 
%         % Save fit results separately
%         save_filename = sprintf('nFitRLWM_datasetLab%d_%d', int32(participant), int32(block));
%         save(save_filename, 'Ms', 'All_Params', 'All_fits');
%         % save_filename = sprintf('sim_dta');
%         % save(save_filename, 'Ms', 'All_Params', 'All_fits');
%     end
% end

% Define RLWM model
% Define RLWM model
curr_model = [];
curr_model.name = 'RLWM';
curr_model.pnames = {'alpha','stick','rho','forget','epsilon','beta','K'};
curr_model.pfixed = [0 0 0 0 0 0 0];
curr_model.fixedvalue = [nan nan nan nan nan nan nan];
curr_model.thetamapping = [1 2 3 4 5 6 7];
curr_model.pMin = [0.1 -0.5 0.3 0.1 0.1 10 3];
curr_model.pMax = [1 0.5 0.7 0.8 1 50 5];
curr_model.interact = 0;
curr_model.value = 1;
curr_model.ID = 'WM0 RL1 r0';

Ms{1} = curr_model;
fit_model = Ms{1};

participants = [6];   % Define participant IDs
blocks = [2];         % Define block numbers

for participant = participants
    for block = blocks

        filename = sprintf('lab%d_%d.xlsx', participant, block);
        expe_data = readmatrix(filename);
        data = expe_data;

        myfitfun = @(p) newerRLWM(p, data, fit_model);

        % --- Particle Swarm Optimization settings ---
        npar = length(curr_model.pMin);
        pso_opts = optimoptions('particleswarm', ...
            'SwarmSize', 2000, ...
            'MaxIterations', 100, ...
            'MaxStallIterations', 30, ...
            'FunctionTolerance', 1e-6, ...
            'Display', 'iter', ...
            'UseParallel', false);  % UseParallel=true if you want to speed it up

        fprintf('Running PSO for participant %d block %d\n', participant, block);
        [param, llh] = particleswarm(myfitfun, npar, curr_model.pMin, curr_model.pMax, pso_opts);

        ntrials = size(data, 1);

        % Compute fit measures
        AIC = 2 * llh + 2 * (length(param) + 1)
        BIC = 2 * llh + log(ntrials) * (length(param) + 1);
        AIC0 = -2 * log(1 / 3) * ntrials;
        psr2 = (AIC0 - AIC) / AIC0;

        fitmeasures(1,:) = [-llh AIC BIC psr2 AIC0];
        fitparams(1,:) = param;

        % Store results
        All_Params{1} = fitparams;
        All_fits(:,:,1) = fitmeasures;

        % Save fit results to new file
        save_filename = sprintf('nFitRLWM_datasetLab%d_%d', int32(participant), int32(block));
        save(save_filename, 'Ms', 'All_Params', 'All_fits');

    end
end
