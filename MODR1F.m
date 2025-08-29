function [sim_data, w_values, set_sizes, alpha, reward_history, choice_history, Q_history, WM_history] = RLWM(theta,expe_data,M,isrewarding,repl)
% This function performs one simulation of the model, and returns simulated
% data in the same format as experimental data
% input
% theta: vector of parameters (size depends on model M)
% expe_data: experimental data matrix that constrains the experiment on
% which the model is simulated (e.g. sequence of blocks, stimuli, correct
% actions, etc.)
% M: structure containing information about model to be simulated.
%% define model parameters 
rng(80);

K=5;
betawm =theta(M.thetamapping(5))
betarl = theta(M.thetamapping(6))
pathbiaswm=theta(M.thetamapping(9))
pathbiasrl = theta(M.thetamapping(10))
alpha = theta(M.thetamapping(1))%learning rate

stick = theta(M.thetamapping(2))% motor perseveration
rho = theta(M.thetamapping(3))
g = theta(M.thetamapping(7))
forget =theta(M.thetamapping(4))%WM decay
forgetr = theta(M.thetamapping(8))


% betawm = 4.7;
% betarl = 9.8;
% alpha = 0.2;%learning rate
% stick = 0.4;% motor perseveration
% rho = 0.6;
% g = 0.1;
% forget = 0.3;%WM decay


% model dependent parameters
% if M.pfixed(6)
%     biasWM = M.fixedvalue(6);% WM learning rate bias
% else
%     biasWM = theta(M.thetamapping(6));
% end
% RL learning rate bias
% if M.pfixed(7)
%     biasRL = M.fixedvalue(7);
% else
%     biasRL = theta(M.thetamapping(7));
% end
% RL r0 value (r0=1 --> H model)
% if M.pfixed(9)
%     r0 = M.fixedvalue(9);
% else
%     r0 = theta(M.thetamapping(9));
% end
% policy compression
% if length(M.pfixed)<10
%     chunk = 0;
% elseif M.pfixed(9)
%     chunk = M.fixedvalue(9);
% else
%     chunk = theta(M.thetamapping(9));
% end
chunk=0;
% set up learning rates [alpha- alpha+]
alphaRL = [alpha alpha];
alphaWM = [1 1];
% if M.value==1
%     or = [r0,1];
% else
%     or = [1,1];
% 
% end

%% set up the simulation experiment

% extract relevant experimental data
Allblocks = expe_data(:,3); %currentBlock
AllReward = expe_data(:,4); %reward obtained in action
AllPatch = expe_data(:,15); %total patches
AllwPat = expe_data(:,1); %selected patch


% create new simulation data
sim_data = expe_data;

% identify number of blocks 
blocks = unique(Allblocks)';

% number of actions
nA = 1;

w_values = [];
set_sizes = [];
reward_history = [];
choice_history = [];
Q_history = cell(length(blocks), 1);
WM_history = cell(length(blocks), 1);

%% start the simulation
% loop over blocks
for bl = blocks
    
    Tb = find(Allblocks == bl);
    % extract experiment information for current block
    choices = AllwPat(Tb);
    
    rewards = AllReward(Tb)/200;
    % rewards_raw = AllReward(Tb);
    % rewards = (rewards_raw - mean(rewards_raw)) / (std(rewards_raw) + 1e-6);
    
    ns = AllPatch(Tb);
    ns=ns(1);
    nA2 = ns;
    Allpatchrew = expe_data(Tb,5:5+ns-1)/200;

    % WM weight
    w = rho*min(1,K/ns);
    
    
    set_sizes = [set_sizes; bl];
    if M.interact
        wint = w;
    else
        wint = 0;
    end
    Q_history{bl} = zeros(length(choices), ns);
    WM_history{bl} = zeros(length(choices), ns);
    % initialize RL/H weights, and WM weights.
    Q = (1/ns)*ones(nA,ns);
    WM = (1/ns)*ones(nA,ns);
    Q2 = 0*ones(nA2,ns);
    WM2 = 0*ones(nA2,ns);
    b= Q;
    reward = 0;
    bRL = (1/ns)*ones(nA,ns);
    bWM = (1/ns)*ones(nA,ns);
    visited = 0*ones(nA,ns);
    w = w*ones(nA, ns);
    %loop over trials - 
    cnt = 0;
    for k = 2:length(choices)
        
        %s = stimuli(k-1);S
        
        if k<3
            % make first choice same as participants
            choice = choices(k-1)+1;
            R1=choices(k-1)+1;
            r = rewards(k-1);
        else
            % make a choice
            
            choice = select(b);

            % store choice
            choices(k-1) = choice-1;
            rewards(k-1) = Allpatchrew(k-2,choice);
            r = Allpatchrew(k-2,choice);
            R1=choices(k-1)+1;
        end
        if k-2 ==0
            R2 = choices(k-1)+1;
        else
            R2 = choices(k-2)+1;
        end
        % reward is deterministic if choice corresponds to target choice
        
        p = r;
        if r == 0 
            visited(1,R1) = 1;
        end
        % r = abs(p - reward);
        x = 1;
        
        if choices(k-1)~=AllwPat(k-1)
            r=r-x;
            if r<0
                r=0;
            end
        else
            cnt = cnt + 1;
            if r~=0
                r=r+x;
            end

            if r>1
                r=1;
            end

        % store reward
        end
        s=r*200;
        reward_history = [reward_history; s];
        choice_history = [choice_history; choice-1];
        
        pwmc  = WM;
        prl = Q;
        
        % if w > 0.99
        %     w = w/2
        % end
       
        for i = 1:ns
            w(1,i)=(pwmc(1,i)*w(1,i))/((pwmc(1,i)*w(1,i))+(prl(1,i)*(1-w(1,i)))+1e-3);
        end
        
        
        % wint=w;
        w_values = [w_values; w];
        set_sizes = [set_sizes; k];
        % model updates
        % WM decay
        
        
        if r==0 
            Q(1,choice) = Q(1,choice) + alphaRL(r+1)*(r-Q(1,choice));
            Q(1,choice) = 0;
            Q2(:,choice) = 0;

        else
           Q(1,choice)  = Q(1,choice) + alphaRL(2)*(r-Q(1,choice));
           Q2(R2,choice) = Q2(R2,choice) + alphaRL(2)*(r-Q2(R2,choice));
        end
        %update WM
        if r==0
            WM(1,choice) = WM(1,choice) + alphaWM(r+1)*(r-WM(1,choice));
            WM(1,choice)=0;
            WM2(:,choice) = 0;
        else
            WM(1,choice) = WM(1,choice) + alphaWM(2)*(r-WM(1,choice));
            WM2(R2,choice) = WM2(R2,choice) + alphaWM(2)*(r-WM2(R2,choice));
            
        end
        % choice
        % R2
        % WM2
        % Q2
        % set up sticky choice
        side=zeros(1,ns);
        side(choice)=1;
        tem = g;
        if R1+1 == 9
            if Allpatchrew(k-1,1) == 0 && visited(1,1)==1
                g = 0;
            end
            Q(1,1) = Q(1,1) + g;
            WM(1,1) = WM(1,1) + g;
            g= tem;
            if Allpatchrew(k-1,R1 - 1) == 0 && visited(1,R1-1)==1
                g = 0;
            end
            WM(1, R1 - 1) = WM(1, R1 - 1) + g;
            Q(1, R1 - 1) = Q(1, R1- 1) + g;
            g =tem;

        elseif R1 - 1 == 0
            if Allpatchrew(k-1,8) == 0 && visited(1,8)==1
                g = 0;
            end
            WM(1,8) = WM(1,8) + g;
            Q(1,8) = Q(1,8) + g;
            g = tem;
            if Allpatchrew(k-1, R1 + 1) == 0 && visited(1,R1+1)==1
                g = 0;
            end
            WM(1, R1 + 1) = WM(1, R1 + 1) + g;
            Q(1, R1 + 1) = Q(1, R1 +1) + g;
            g=tem;

        else 
            if Allpatchrew(k-1,R1 - 1) == 0 && visited(1,R1 - 1)==1
                g = 0;
            end
            WM(1, R1 - 1) = WM(1, R1 - 1) + g;
            Q(1, R1 - 1) = Q(1, R1- 1) + g;
            g=tem;
            if Allpatchrew(k-1,R1 + 1) == 0 && visited(1,R1 + 1)==1
                g = 0;
            end
            WM(1, R1 + 1) = WM(1, R1 + 1) + g;
            Q(1, R1 + 1) = Q(1, R1 +1) + g;
            g=tem;
        end

        if R1+2 == 9
            if Allpatchrew(k-1,1) == 0 && visited(1,1)==1
                g = 0;
            end
            Q(1,1) = Q(1,1) + g/2;
            WM(1,1) = WM(1,1) + g/2;
            g= tem;
            if Allpatchrew(k-1,R1 - 2) == 0 && visited(1,R1 - 2)==1
                g = 0;
            end
            WM(1, R1 - 2) = WM(1, R1 - 2) + g/2;
            Q(1, R1 -2) = Q(1, R1-2) + g/2;
            g=tem;

        elseif R1 - 2 == 0
            if Allpatchrew(k-1,8) == 0 && visited(1,8)==1
                g = 0;
            end
            WM(1,8) = WM(1,8) + g/2;
            Q(1,8) = Q(1,8) + g/2;
            g=tem;
            if Allpatchrew(k-1,R1 + 2) == 0 && visited(1,R1 + 2)==1
                g = 0;
            end
            WM(1, R1 + 2) = WM(1, R1 + 2) + g/2;
            Q(1, R1 + 2) = Q(1, R1 +2) + g/2;
            g=tem;
        elseif R1+ 2 == 10
            if Allpatchrew(k-1,2) == 0 && visited(1,2)==1
                g = 0;
            end
            Q(1,2) = Q(1,2) + g/2;
            WM(1,2) = WM(1,2) + g/2;
            g=tem;
            if Allpatchrew(k-1,R1 - 2) == 0 && visited(1,R1 - 2)==1
                g = 0;
            end
            WM(1, R1 - 2) = WM(1, R1 - 2) + g/2;
            Q(1, R1 -2) = Q(1, R1-2) + g/2;
            g=tem;
        elseif R1 - 2 == -1
            if Allpatchrew(k-1,7) == 0 && visited(1,7)==1
                g = 0;
            end
            WM(1,7) = WM(1,7) + g/2;
            Q(1,7) = Q(1,7) + g/2;
            g=tem;
            if Allpatchrew(k-1,R1 + 2) == 0 && visited(1,R1+2)==1
                g = 0;
            end
            WM(1, R1 + 2) = WM(1, R1 + 2) + g/2;
            Q(1, R1 + 2) = Q(1, R1 +2) + g/2;
            g=tem;
        else 
            if Allpatchrew(k-1,R1- 2) == 0 && visited(1,R1-2)==1
                g = 0;
            end
            WM(1, R1 - 2) = WM(1, R1 - 2) + g/2;
            Q(1, R1 - 2) = Q(1, R1- 2) + g/2;
            g=tem;
            if Allpatchrew(k-1,R1 + 2) == 0 && visited(1,R1+2)==1
                g = 0;
            end
            WM(1, R1 + 2) = WM(1, R1 +2) + g/2;
            Q(1, R1 + 2) = Q(1, R1 +2) + g/2;
            g=tem;
        end

        if R1+3 == 9
            if Allpatchrew(k-1,1) == 0 && visited(1,1)==1
                g = 0;
            end
            Q(1,1) = Q(1,1) + g/4;
            WM(1,1) = WM(1,1) + g/4;
            g=tem;
            if Allpatchrew(k-1,R1 - 3) == 0 && visited(1,R1 - 3)==1
                g = 0;
            end
            WM(1, R1 - 3) = WM(1, R1 - 3) + g/4;
            Q(1, R1 -3) = Q(1, R1-3) + g/4;
            g=tem;
        elseif R1+3 == 10
            if Allpatchrew(k-1,2) == 0 && visited(1,2)==1
                g = 0;
            end
            Q(1,2) = Q(1,2) + g/4;
            WM(1,2) = WM(1,2) + g/4;
            g=tem;
            if Allpatchrew(k-1,R1 - 3) == 0 && visited(1,R1 - 3)==1
                g = 0;
            end
            WM(1, R1 - 3) = WM(1, R1 - 3) + g/4;
            Q(1, R1 -3) = Q(1, R1-3) + g/4;
            g=tem;
        elseif R1+3 == 11
            if Allpatchrew(k-1,3) == 0 && visited(1,3)==1
                g = 0;
            end
            Q(1,3) = Q(1,3) + g/4;
            WM(1,3) = WM(1,3) + g/4;
            g=tem;
            if Allpatchrew(k-1,R1 - 3) == 0 && visited(1,R1 - 3)==1
                g = 0;
            end
            WM(1, R1 - 3) = WM(1, R1 - 3) + g/4;
            Q(1, R1 -3) = Q(1, R1-3) + g/4;
            g=tem;
        elseif R1 - 3 == 0
            if Allpatchrew(k-1,8) == 0 && visited(1,8)==1
                g = 0;
            end
            WM(1,8) = WM(1,8) + g/4;
            Q(1,8) = Q(1,8) + g/4;
            g=tem;
            if Allpatchrew(k-1,R1 + 3) == 0 && visited(1,R1+3)==1
                g = 0;
            end
            WM(1, R1 + 3) = WM(1, R1 + 3) + g/4;
            Q(1, R1 + 3) = Q(1, R1 +3) + g/4;
            g=tem;
        elseif R1 - 3 == -1
            if Allpatchrew(k-1,7) == 0 && visited(1,7)==1
                g = 0;
            end
            WM(1,7) = WM(1,7) +g/4;
            Q(1,7) = Q(1,7) + g/4;
            g=tem;
            if Allpatchrew(k-1,R1 + 3) == 0 && visited(1,R1 + 3)==1
                g = 0;
            end
            WM(1, R1 + 3) = WM(1, R1 + 3) + g/4;
            Q(1, R1 + 3) = Q(1, R1 +3) + g/4;
            g=tem;
        elseif R1 - 3 == -2
            if Allpatchrew(k-1,6) == 0 && visited(1,6)==1
                g = 0;
            end
            WM(1,6) = WM(1,6) + g/4;
            Q(1,6) = Q(1,6) + g/4;
            g=tem;
            if Allpatchrew(k-1,R1 + 3) == 0 && visited(1,R1 + 3)==1
                g = 0;
            end
            WM(1, R1 + 3) = WM(1, R1 + 3) + g/4;
            Q(1, R1 + 3) = Q(1, R1 +3) + g/4;
            g=tem;
        else 
            if Allpatchrew(k-1,R1 - 3) == 0 && visited(1,R1 - 3)==1
                g = 0;
            end
            WM(1, R1 - 3) = WM(1, R1 - 3) + g/4;
            Q(1, R1 - 3) = Q(1, R1- 3) + g/4;
            g=tem;
            if Allpatchrew(k-1,R1 + 3) == 0 && visited(1,R1+3)==1
                g = 0;
            end
            WM(1, R1 + 3) = WM(1, R1 +3) + g/4;
            Q(1, R1 + 3) = Q(1, R1 +3) + g/4;
            g=tem;
        end

        % W = zeros(1,ns);
        % R = zeros(1,ns);
        % if R1+1 == 9
        %     if Allpatchrew(k-1,1) == 0 && visited(1,1)==1
        %         g = 0;
        %     end
        %     R(1,1) = R(1,1) + g;
        %     W(1,1) = W(1,1) + g;
        %     g= tem;
        %     if Allpatchrew(k-1,R1 - 1) == 0 && visited(1,R1-1)==1
        %         g = 0;
        %     end
        %     W(1, R1 - 1) = W(1, R1 - 1) + g;
        %     R(1, R1 - 1) = R(1, R1- 1) + g;
        %     g =tem;
        % 
        % elseif R1 - 1 == 0
        %     if Allpatchrew(k-1,8) == 0 && visited(1,8)==1
        %         g = 0;
        %     end
        %     W(1,8) = W(1,8) + g;
        %     R(1,8) = R(1,8) + g;
        %     g = tem;
        %     if Allpatchrew(k-1, R1 + 1) == 0 && visited(1,R1+1)==1
        %         g = 0;
        %     end
        %     W(1, R1 + 1) = W(1, R1 + 1) + g;
        %     R(1, R1 + 1) = R(1, R1 +1) + g;
        %     g=tem;
        % 
        % else 
        %     if Allpatchrew(k-1,R1 - 1) == 0 && visited(1,R1 - 1)==1
        %         g = 0;
        %     end
        %     W(1, R1 - 1) = W(1, R1 - 1) + g;
        %     R(1, R1 - 1) = R(1, R1- 1) + g;
        %     g=tem;
        %     if Allpatchrew(k-1,R1 + 1) == 0 && visited(1,R1 + 1)==1
        %         g = 0;
        %     end
        %     W(1, R1 + 1) = W(1, R1 + 1) + g;
        %     R(1, R1 + 1) = R(1, R1 +1) + g;
        %     g=tem;
        % end
        % 
        % if R1+2 == 9
        %     if Allpatchrew(k-1,1) == 0 && visited(1,1)==1
        %         g = 0;
        %     end
        %     R(1,1) = R(1,1) + g/2;
        %     W(1,1) = W(1,1) + g/2;
        %     g= tem;
        %     if Allpatchrew(k-1,R1 - 2) == 0 && visited(1,R1 - 2)==1
        %         g = 0;
        %     end
        %     W(1, R1 - 2) = W(1, R1 - 2) + g/2;
        %     R(1, R1 -2) = R(1, R1-2) + g/2;
        %     g=tem;
        % 
        % elseif R1 - 2 == 0
        %     if Allpatchrew(k-1,8) == 0 && visited(1,8)==1
        %         g = 0;
        %     end
        %     W(1,8) = W(1,8) + g/2;
        %     R(1,8) = R(1,8) + g/2;
        %     g=tem;
        %     if Allpatchrew(k-1,R1 + 2) == 0 && visited(1,R1 + 2)==1
        %         g = 0;
        %     end
        %     W(1, R1 + 2) = W(1, R1 + 2) + g/2;
        %     R(1, R1 + 2) = R(1, R1 +2) + g/2;
        %     g=tem;
        % elseif R1+ 2 == 10
        %     if Allpatchrew(k-1,2) == 0 && visited(1,2)==1
        %         g = 0;
        %     end
        %     R(1,2) = R(1,2) + g/2;
        %     W(1,2) = W(1,2) + g/2;
        %     g=tem;
        %     if Allpatchrew(k-1,R1 - 2) == 0 && visited(1,R1 - 2)==1
        %         g = 0;
        %     end
        %     W(1, R1 - 2) = W(1, R1 - 2) + g/2;
        %     R(1, R1 -2) = R(1, R1-2) + g/2;
        %     g=tem;
        % elseif R1 - 2 == -1
        %     if Allpatchrew(k-1,7) == 0 && visited(1,7)==1
        %         g = 0;
        %     end
        %     W(1,7) = W(1,7) + g/2;
        %     R(1,7) = R(1,7) + g/2;
        %     g=tem;
        %     if Allpatchrew(k-1,R1 + 2) == 0 && visited(1,R1+2)==1
        %         g = 0;
        %     end
        %     W(1, R1 + 2) = W(1, R1 + 2) + g/2;
        %     R(1, R1 + 2) = R(1, R1 +2) + g/2;
        %     g=tem;
        % else 
        %     if Allpatchrew(k-1,R1- 2) == 0 && visited(1,R1-2)==1
        %         g = 0;
        %     end
        %     W(1, R1 - 2) = W(1, R1 - 2) + g/2;
        %     R(1, R1 - 2) = R(1, R1- 2) + g/2;
        %     g=tem;
        %     if Allpatchrew(k-1,R1 + 2) == 0 && visited(1,R1+2)==1
        %         g = 0;
        %     end
        %     W(1, R1 + 2) = W(1, R1 +2) + g/2;
        %     R(1, R1 + 2) = R(1, R1 +2) + g/2;
        %     g=tem;
        % end
        % 
        % if R1+3 == 9
        %     if Allpatchrew(k-1,1) == 0 && visited(1,1)==1
        %         g = 0;
        %     end
        %     R(1,1) = R(1,1) + g/4;
        %     W(1,1) = W(1,1) + g/4;
        %     g=tem;
        %     if Allpatchrew(k-1,R1 - 3) == 0 && visited(1,R1 - 3)==1
        %         g = 0;
        %     end
        %     W(1, R1 - 3) = W(1, R1 - 3) + g/4;
        %     R(1, R1 -3) = R(1, R1-3) + g/4;
        %     g=tem;
        % elseif R1+3 == 10
        %     if Allpatchrew(k-1,2) == 0 && visited(1,2)==1
        %         g = 0;
        %     end
        %     R(1,2) = R(1,2) + g/4;
        %     W(1,2) = W(1,2) + g/4;
        %     g=tem;
        %     if Allpatchrew(k-1,R1 - 3) == 0 && visited(1,R1 - 3)==1
        %         g = 0;
        %     end
        %     W(1, R1 - 3) = W(1, R1 - 3) + g/4;
        %     R(1, R1 -3) = R(1, R1-3) + g/4;
        %     g=tem;
        % elseif R1+3 == 11
        %     if Allpatchrew(k-1,3) == 0 && visited(1,3)==1
        %         g = 0;
        %     end
        %     R(1,3) = R(1,3) + g/4;
        %     W(1,3) = W(1,3) + g/4;
        %     g=tem;
        %     if Allpatchrew(k-1,R1 - 3) == 0 && visited(1,R1 - 3)==1
        %         g = 0;
        %     end
        %     W(1, R1 - 3) = W(1, R1 - 3) + g/4;
        %     R(1, R1 -3) = R(1, R1-3) + g/4;
        %     g=tem;
        % elseif R1 - 3 == 0
        %     if Allpatchrew(k-1,8) == 0 && visited(1,8)==1
        %         g = 0;
        %     end
        %     W(1,8) = W(1,8) + g/4;
        %     R(1,8) = R(1,8) + g/4;
        %     g=tem;
        %     if Allpatchrew(k-1,R1 + 3) == 0 && visited(1,R1+3)==1
        %         g = 0;
        %     end
        %     W(1, R1 + 3) = W(1, R1 + 3) + g/4;
        %     R(1, R1 + 3) = R(1, R1 +3) + g/4;
        %     g=tem;
        % elseif R1 - 3 == -1
        %     if Allpatchrew(k-1,7) == 0 && visited(1,7)==1
        %         g = 0;
        %     end
        %     W(1,7) = W(1,7) +g/4;
        %     R(1,7) = R(1,7) + g/4;
        %     g=tem;
        %     if Allpatchrew(k-1,R1 + 3) == 0 && visited(1,R1 + 3)==1
        %         g = 0;
        %     end
        %     W(1, R1 + 3) = W(1, R1 + 3) + g/4;
        %     R(1, R1 + 3) = R(1, R1 +3) + g/4;
        %     g=tem;
        % elseif R1 - 3 == -2
        %     if Allpatchrew(k-1,6) == 0 && visited(1,6)==1
        %         g = 0;
        %     end
        %     W(1,6) = W(1,6) + g/4;
        %     R(1,6) = R(1,6) + g/4;
        %     g=tem;
        %     if Allpatchrew(k-1,R1 + 3) == 0 && visited(1,R1 + 3)==1
        %         g = 0;
        %     end
        %     W(1, R1 + 3) = W(1, R1 + 3) + g/4;
        %     R(1, R1 + 3) = R(1, R1 +3) + g/4;
        %     g=tem;
        % else 
        %     if Allpatchrew(k-1,R1 - 3) == 0 && visited(1,R1 - 3)==1
        %         g = 0;
        %     end
        %     W(1, R1 - 3) = W(1, R1 - 3) + g/4;
        %     R(1, R1 - 3) = R(1, R1- 3) + g/4;
        %     g=tem;
        %     if Allpatchrew(k-1,R1 + 3) == 0 && visited(1,R1+3)==1
        %         g = 0;
        %     end
        %     W(1, R1 + 3) = W(1, R1 +3) + g/4;
        %     R(1, R1 + 3) = R(1, R1 +3) + g/4;
        %     g=tem;
        % end

        % compute policy compression
        if chunk>0
            for s=1:ns
                W = Q(1,choice)+stick*side;
                bRLs(1,:) = exp(beta*W);
                bRLs(1,:) = epsilon/ns + (1-epsilon)*bRLs(1,:)/sum(bRLs(1,:));
                W = WM(1,choice)+stick*side;
                bWMs(1,:) = exp(beta*W);
                bWMs(1,:) = epsilon/ns + (1-epsilon)*bWMs(1,:)/sum(bWMs(1,:));
            end
            bs = w*mean(bWMs) + (1-w)*mean(bRLs);
        end
        bs= 0;
        t = Q(1,R1);
        W =  Q(1,:)+stick*side+chunk*bs;
        if r==0 
            W(1,R1) = t;
        end
        epsilon = 1e-6;
        for i = 1:ns
            W(1,i) = W(1,i) + pathbiasrl*Q2(choice,i);
        end
        
        bRL = exp(betarl*W + epsilon);
        
        
        % include random lapses
        bRL = bRL/sum(bRL);
        
        % set up WM policy with sticky and compression
        t = WM(1,R1);
        W =  WM(1,:)+stick*side+chunk*bs;
        if r==0 
            W(1,R1) = t;
        end
        for i = 1:ns
            W(1,i) = W(1,i) + pathbiaswm*WM2(choice,i);
        end
        bWM = exp(betawm*W + epsilon);
        
        
        % include random lapses
        bWM = bWM/sum(bWM);
        
        % overall policy is the mixture
        WM = WM - forget*WM;
        WM2 = WM2 - forgetr*WM2;
        
        for i = 1:ns
            b(1,i) = w(1,i)*bWM(1,i) + (1-w(1,i))*bRL(1,i);
        end
        % b = w*bWM + 1-w*bRL;
        b = b/sum(b);
        
        reward = p;
        % Q2
        % Q
        % WM2
        % WM
        
    end
    
    % store rewards and choices for this block
    Allrewards(Tb) = rewards*200;
    Allchoices(Tb) = choices;
    sim_data(Tb,4)=rewards*200;
    sim_data(Tb,1)=choices;

end
end

function a = select(pr)
    % % Implement random choice selection based on a probability distribution
     a = find([0 cumsum(pr)] < rand, 1, 'last');
     % Select the index of the value with the highest probability
     % [~, a] = max(pr);
end

choice_accuracy = nan(6,4);
runGenRec = true; % Set to true to re-run the generate and recover (SLOW)
if runGenRec
    clear all;
    
    % Parameters
    gen_m = 1;
    n_sims = 1; % Number of simulations to average over
    participants = 1:1;
    blocks = 1:5;
    colors = lines(length(participants)); % Colors for participants
    
    % Initialize storage
    all_w_by_block = cell(length(blocks), 1); % WM contributions per block
    reward_diff_matrix = zeros(length(participants), length(blocks)); % Reward differences
    alpha_matrix = zeros(length(participants), length(blocks)); % Alpha values
    actual_rewards_all = cell(length(participants), length(blocks)); % Store actual rewards
    simulated_rewards_all = cell(length(participants), length(blocks)); % Store simulated rewards
    
    for b = 2:2%length(blocks)
        all_w_by_block{b} = cell(length(participants), 1);
    end

    % Process each participant and block
    for p_idx = 1:length(participants)
        p = participants(p_idx);
        
        for b_idx = 2:2%length(blocks)
            b = blocks(b_idx);
            
            % Load dataset
            dataset_file = sprintf('lab%d_%d.xlsx', p, b);
            % dataset_file = sprintf('simulated_data.xlsx');
            try
                X = readmatrix(dataset_file);
            catch
                error('Dataset not found: %s', dataset_file);
            end
            
            % Load fit resultsFitRLWM_datasetLab1_2_MsAll_ParamsAll_fits.mat
            fit_file = sprintf('tttmodR1FFitRLWM_datasetLab%d_%d.mat', p, b);
            % fit_file = sprintf('sim_dta.mat');
            try
                load(fit_file, 'All_Params', 'Ms');
            catch
                error('Fit file not found: %s', fit_file);
            end
            
            % Get generative parameters
            gen_params = All_Params{gen_m};
            
            % Initialize temporary storage for simulations
            w_sims = cell(n_sims, 1);
            reward_diffs = zeros(n_sims, 1);
            alpha_sims = zeros(n_sims, 1);
            actual_rewards_trials = X(:,4); % Actual rewards for each trial
            simulated_rewards_trials = zeros(size(X,1), n_sims); % Simulated rewards for each trial
            
            % Run simulations
            for sim = 1:n_sims
                
                isrewarding = [1,0,0,1,1,0,1,0];
                repl = [2,0,0,4,8,0,16,0];
                [sim_data, w, set_sizes, alpha, reward_history, choice_history,Q_history, WM_history] = RLWM(gen_params(1,:), X, Ms{gen_m},isrewarding,repl);
                block_to_plot = 2;
                Q_block = Q_history{block_to_plot};
                WM_block = WM_history{block_to_plot};
                num_patches = 8;

                figure;
                hold on;
                title(sprintf('Q-values for Each Patch (Block %d)', block_to_plot));
                xlabel('Trial Number');
                ylabel('Q-value');

                colors = lines(num_patches); % Different colors for each patch
                for patch = 1:num_patches
                    plot(Q_block(:, patch), 'Color', colors(patch, :), 'LineWidth', 1.5, 'DisplayName', sprintf('Patch %d', patch));
                end
                legend('show');
                grid on;
                hold off;

                % Plot WM-values
                figure;
                hold on;
                title(sprintf('WM-values for Each Patch (Block %d)', block_to_plot));
                xlabel('Trial Number');
                ylabel('WM-value');
                
                for patch = 1:num_patches
                    plot(WM_block(:, patch), 'Color', colors(patch, :), 'LineWidth', 1.5, 'DisplayName', sprintf('Patch %d', patch));
                end
                legend('show');
                grid on;
                hold off;
              
                actual_choices = X(:, 1);            % Experimental choices (from data)
                simulated_choices = sim_data(:, 1);  % Simulated choices (from RLWM output)

                % Make sure both vectors have the same length
                if length(simulated_choices) ~= length(actual_choices)
                    error('Simulated and actual choices differ in length!');
                end

                % Calculate percentage of matching choices
                n_matches = sum(simulated_choices == actual_choices);
                accuracy_percent = (n_matches / length(actual_choices)) * 100;

                fprintf('Subject %d, Block %d, Simulation %d: Choice match accuracy = %.2f%%\n', ...
                    p, b, sim, accuracy_percent);

                actual_rewards = sum(X(:,4)); % Assuming rewards in column 4
                simulated_rewards = sum(sim_data(:,4));
                reward_diffs(sim) = simulated_rewards - actual_rewards;
                
                % Store WM contributions, alpha, and simulated rewards for this simulation
                w_sims{sim} = w;
                alpha_sims(sim) = alpha;
                simulated_rewards_trials(:, sim) = sim_data(:,4); % Store simulated rewards per trial
            end
            
            % Average WM contributions across simulations
            %avg_w = mean(cat(3, w_sims{:}), 3); % Average along the 3rd dimension
            %all_w_by_block{b_idx}{p_idx} = avg_w;
            
            % Average reward differences and alpha across simulations
            reward_diff_matrix(p_idx, b_idx) = mean(reward_diffs);
            alpha_matrix(p_idx, b_idx) = mean(alpha_sims);
            
            % Store actual and simulated rewards for this participant and block
            actual_rewards_all{p_idx, b_idx} = actual_rewards_trials;
            simulated_rewards_all{p_idx, b_idx} = mean(simulated_rewards_trials, 2); % Average across simulations
            experimental_choices = X(:, 1); % Assuming choices are in the first column

            % Plot simulated and experimental choices
            
            figure;
            hold on;
            plot(choice_history, 'o-', 'LineWidth', 1.5, 'MarkerSize', 8, 'DisplayName', 'Simulated Choices');
            
            plot(experimental_choices, 'x-', 'LineWidth', 1.5, 'MarkerSize', 8, 'DisplayName', 'Experimental Choices');
            
            xlabel('Trial Number');
            ylabel('Choice');
            ylim([0, max([choice_history; experimental_choices]) + 1]); % Adjust y-axis limits
            legend('show');
            grid on;
            hold off;
        end
    end
    
    % Plot reward differences
    figure;
    hold on;
    title('Actual - Simulated Reward Difference by Block');
    xlabel('Block Number');
    ylabel('Reward Difference');
    
    for p_idx = 1:length(participants)
        plot(blocks, reward_diff_matrix(p_idx,:), 'Color', colors(p_idx,:), ...
            'Marker', 'o', 'LineStyle', '-', 'LineWidth', 1.5, ...
            'DisplayName', sprintf('Participant %d', participants(p_idx)));
    end
    legend('show');
    grid on;
    hold off;
    
    % Plot alpha values
    figure;
    hold on;
    title('Alpha Values by Block');
    xlabel('Block Number');
    ylabel('Alpha');
    
    for p_idx = 1:length(participants)
        plot(blocks, alpha_matrix(p_idx,:), 'Color', colors(p_idx,:), ...
            'Marker', 'o', 'LineStyle', '-', 'LineWidth', 1.5, ...
            'DisplayName', sprintf('Participant %d', participants(p_idx)));
    end
    legend('show');
    grid on;
    hold off;
    
    % Plot histograms of reward differences for each block
    bin_edges = -6000:1000:6000; % Define bin edges for the histogram
    for b_idx = 2:2%length(blocks)
        figure;
        hold on;
        title(sprintf('Reward Difference Distribution - Block %d', blocks(b_idx)));
        xlabel('Reward Difference');
        ylabel('Number of Participant-Block Pairs');
        
        % Extract reward differences for this block
        reward_diffs_block = reward_diff_matrix(:, b_idx);
        
        % Plot histogram
        histogram(reward_diffs_block, bin_edges, 'FaceColor', [0.5 0.5 0.5], 'EdgeColor', 'k');    
        % Add vertical line at zero for reference
        xline(0, 'r--', 'LineWidth', 1.5);
        
        grid on;
        hold off;
    end
end