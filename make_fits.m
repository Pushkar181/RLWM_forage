% curr_model = [];
% curr_model.name = 'RLWM';
% curr_model.pnames = {'alpha','beta_WM','beta_RL','forget_degree','agent_capacity'};
% curr_model.pfixed = [0 0 0 0 0];
% curr_model.fixedvalue = [nan nan nan nan nan];
% curr_model.thetamapping = [1 2 3 4 5];
% % curr_model.pMin = [0 0.1 0.1 0.43 0 0 0.4];
% % curr_model.pMax = [0 0.1 0.1 0.43 1 1 0.4];3333
% curr_model.pMin = [0.1 0.1 0.1 0.1 0.1];
% curr_model.pMax = [1 10 10 1 1];
% curr_model.interact = 0;
% curr_model.value = 1;
% curr_model.ID = 'WM0 RL1 r0';
% Ms{1} = curr_model;
% 
% niter =200;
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
%         myfitfun = @(p) newRLWM(p, data, fit_model);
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
%         save_filename = sprintf('FitRLWM_datasetLab%d_%d', int32(participant), int32(block));
%         save(save_filename, 'Ms', 'All_Params', 'All_fits');
%         % save_filename = sprintf('sim_dta');
%         % save(save_filename, 'Ms', 'All_Params', 'All_fits');
%     end
% end
curr_model = [];
curr_model.name = 'RLWM';
curr_model.pnames = {'alpha','beta_WM','beta_RL','forget_degree','agent_capacity'};
curr_model.pfixed = [0 0 0 0 0];
curr_model.fixedvalue = [nan nan nan nan nan];
curr_model.thetamapping = [1 2 3 4 5];

curr_model.pMin = [0.1 0.1 0.1 0.1 0.1];
curr_model.pMax = [1 1 1 1 1];

curr_model.interact = 0;
curr_model.value = 1;
curr_model.ID = 'WM0 RL1 r0';

Ms{1} = curr_model;

niter = 20; % Reduce for faster GA runs; can tune up later
fit_model = Ms{1};
participants = [6];
blocks = [2];

for participant = participants
    for block = blocks

        filename = sprintf('lab%d_%d.xlsx', participant, block);
        expe_data = readmatrix(filename);
        data = expe_data;

        sofar = [];
        myfitfun = @(p) newRLWM(p, data, fit_model);

        lb = curr_model.pMin;
        ub = curr_model.pMax;
        npar = length(lb);

        options = optimoptions('ga', ...
            'Display', 'off', ...  % Use 'iter' to watch progress
            'MaxGenerations', 100, ...
            'PopulationSize', 100, ...
            'UseParallel', false, ...
            'FunctionTolerance', 1e-6);

        for it = 1:niter
            participant
            it

            [p, fval] = ga(myfitfun, npar, [], [], [], [], lb, ub, [], options);
            sofar(it, :) = [p, fval];
        end

        [llh, i] = min(sofar(:, end));
        param = sofar(i(1), 1:end - 1);
        ntrials = size(data, 1);

        % Compute AIC, BIC
        AIC = 2 * llh + 2 * (length(param) + 1);
        BIC = 2 * llh + log(ntrials) * (length(param) + 1);
        AIC0 = -2 * log(1 / 3) * ntrials;
        psr2 = (AIC0 - AIC) / AIC0;

        fitmeasures(1,:) = [-llh AIC BIC psr2 AIC0];
        fitparams(1,:) = param;

        All_Params{1} = fitparams;
        All_fits(:,:,1) = fitmeasures;

        save_filename = sprintf('FitRLWM_datasetLab%d_%d', int32(participant), int32(block));
        save(save_filename, 'Ms', 'All_Params', 'All_fits');

    end
end
