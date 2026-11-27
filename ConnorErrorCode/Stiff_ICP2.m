function [StiffMovedSTL, E, error_check, R, T] = Stiff_ICP2(StationaryTR, MovingTR, Options)

% Options.epsilon = 1e-3; %make smaller to refine fit
% Options.ShowPlots = 1; %turn off to speed up
% Options.IgnoreBoundary = 1; %On if one mesh is smaller than another
% Options.UseDistance = 1;  %keep on
% Options.UseNormal = 1; %turn on for round objects
% Options.UseCurvature = 1; %keep off for speed. maybe use for bumpy objects
% Options.CurvatureNeighbour=100;
% Options.Iterations = 50; %increase for better fit
% Options.MovingLandMarks = []; % use to minimise points being used, automatically disables normals/curvature and boundary weighting
% Options.StationaryLandMarks = []; % use to minimise points being used, automatically disables normals/curvature and boundary weighting
% Options.Minimisation = 'Plane'; % defines fitting method, 'Point' to point or point to 'Plane'
% Options.PlotEvery   = 1;        % throttle plotting
% Options.UseGPU      = 0;   % GPU option
% Options.UsePCNormals= 0;  % pcnormals option


%% ---------- Default options ----------
if ~isfield(Options, 'epsilon'),             Options.epsilon = 1e-3;      end
if ~isfield(Options, 'ShowPlots'),           Options.ShowPlots = 1;       end
if ~isfield(Options, 'IgnoreBoundary'),      Options.IgnoreBoundary = 1;  end
if ~isfield(Options, 'UseDistance'),         Options.UseDistance = 1;     end
if ~isfield(Options, 'UseNormal'),           Options.UseNormal = 1;       end
if ~isfield(Options, 'UseCurvature'),        Options.UseCurvature = 1;    end
if ~isfield(Options, 'CurvatureNeighbour'),  Options.CurvatureNeighbour = 100; end
if ~isfield(Options, 'Iterations'),          Options.Iterations = 500;    end
if ~isfield(Options, 'MovingLandMarks'),     Options.MovingLandMarks = []; end
if ~isfield(Options, 'StationaryLandMarks'), Options.StationaryLandMarks = []; end
if ~isfield(Options, 'Minimisation'),        Options.Minimisation = 'Plane'; end % 'Point' or 'Plane'
if ~isfield(Options, 'PlotEvery'),           Options.PlotEvery   = 1;     end   % throttle plotting
if ~isfield(Options, 'UseGPU'),              Options.UseGPU      = 0;     end   % GPU option
if ~isfield(Options, 'UsePCNormals'),        Options.UsePCNormals= 0;     end   % pcnormals option

error_check = 0;

% Default outputs in case ICP exits early
R = eye(3);
T = [0 0 0];

%% ---------- Data selection ----------
MovingPoints = MovingTR.Points;

if isempty(Options.MovingLandMarks)
    TransformedPoints = MovingTR.Points;
else
    % Landmark-only ICP: use only selected vertices
    TransformedPoints      = MovingTR.Points(Options.MovingLandMarks,:);
    Options.UseNormal      = 0;
    Options.UseCurvature   = 0;
end

if isempty(Options.StationaryLandMarks)
    StationaryPoints = StationaryTR.Points;
else
    StationaryPoints = StationaryTR.Points(Options.StationaryLandMarks,:);
    % Indices no longer match freeBoundary, so disable boundary weighting
    if Options.IgnoreBoundary
        warning('IgnoreBoundary disabled because StationaryLandMarks are used.');
    end
    Options.IgnoreBoundary = 0;
end

numPtsMove = size(TransformedPoints,1);
numPtsStat = size(StationaryPoints,1);

%% ---------- Boundary vertices (only valid when using full stationary mesh) ----------
if isempty(Options.StationaryLandMarks)
    BoundryFaces  = freeBoundary(StationaryTR);
    BoundryPoints = unique(BoundryFaces(:));   % boundary vertex indices
else
    BoundryPoints = [];
end

%% ---------- Curvature precomputation ----------
if Options.UseCurvature == 1 && isempty(Options.MovingLandMarks)
    Tri_edges_Stat   = edges(StationaryTR);
    edgelength_Stat  = vecnorm(StationaryTR.Points(Tri_edges_Stat(:,1)) - ...
                               StationaryTR.Points(Tri_edges_Stat(:,2)),2,2);
    curvRadiusStat   = max(edgelength_Stat)*2;
    [~,~,StationaryCurve] = get_curvature(StationaryTR.Points, curvRadiusStat);

    Tri_edges_Move   = edges(MovingTR);
    edgelength_Move  = vecnorm(MovingTR.Points(Tri_edges_Move(:,1)) - ...
                               MovingTR.Points(Tri_edges_Move(:,2)),2,2);
    curvRadiusMove   = max(edgelength_Move)*2;
else
    StationaryCurve  = [];
    Tri_edges_Move   = [];
    curvRadiusMove   = [];
end

%% ---------- Normals precomputation ----------
usePCNormals = Options.UsePCNormals && exist('pcnormals','file')==2 && exist('pointCloud','class')==8;

if Options.UseNormal == 1 && isempty(Options.MovingLandMarks)
    if usePCNormals
        pcStat = pointCloud(StationaryTR.Points);
        StationaryNormal = pcnormals(pcStat);
    else
        StationaryNormal = vertexNormal(StationaryTR);
    end
else
    StationaryNormal = [];
end

%% ---------- KD-tree / GPU for nearest neighbours ----------
useKDTree = false;
KDTree    = [];
useGPU    = false;

if Options.UseGPU
    if (exist('gpuArray','file')==2 || exist('gpuArray','class')==8)
        useGPU = true;
        gStationaryPoints = gpuArray(StationaryPoints);
    else
        warning('UseGPU requested but GPU/Parallel Toolbox not available; using CPU instead.');
    end
end

if ~useGPU
    if exist('KDTreeSearcher','class') == 8
        KDTree   = KDTreeSearcher(StationaryPoints);
        useKDTree = true;
    end
end

%% ---------- Plot initial ----------
if Options.ShowPlots == 1
    fig = figure;
    fig.Position = [0 0 500 500];

    if isempty(Options.MovingLandMarks)
        p = trimesh(StationaryTR, 'facecolor', 'r', 'EdgeColor','none', 'FaceAlpha',0.5); %#ok<NASGU>
        hold on;
        h = trimesh(MovingTR,     'facecolor', 'g', 'EdgeColor','none', 'FaceAlpha',0.5);
        grid on;
        xlabel('x'); ylabel('y'); zlabel('z');
        view([5,70]);
        axis equal;
        legend('Template Mesh', 'Moving Mesh (scan)', 'Location','northoutside','FontSize',14)
    else
        p = scatter3(TransformedPoints(:,1),TransformedPoints(:,2),TransformedPoints(:,3),'*r');
        hold on;
        h = scatter3(StationaryPoints(:,1),StationaryPoints(:,2),StationaryPoints(:,3),'.b');
        grid on;
        xlabel('x'); ylabel('y'); zlabel('z');
        view(3);
        axis equal;
        legend('Moving', 'Stationary', 'Location','best')
    end
    drawnow;
else
    p = []; %#ok<NASGU>
    h = [];
end

%% ---------- Initialise transform ----------
Trans_vec = zeros(1,3);
R_mat     = eye(3);

X    = [R_mat; Trans_vec];
Xn_1 = 10*X;  % ensure first iteration runs

E = nan(Options.Iterations + 1,1);
GlobalCount = 1;

R_list = cell(Options.Iterations + 1,1);
T_list = cell(Options.Iterations + 1,1);

%% ---------- Main ICP loop ----------
while (GlobalCount <= Options.Iterations+1) && (norm(X - Xn_1) >= Options.epsilon)

    %% Apply current incremental transform to working point set
    TransformedPoints = (TransformedPoints * R_mat) + Trans_vec;

    %% Update plot (throttled)
    if Options.ShowPlots == 1 && (mod(GlobalCount, Options.PlotEvery)==0 || GlobalCount == 1)
        if isempty(Options.MovingLandMarks)
            set(h, 'Vertices', TransformedPoints);
        else
            set(p, 'XData', TransformedPoints(:,1), ...
                   'YData', TransformedPoints(:,2), ...
                   'ZData', TransformedPoints(:,3));
        end
        axis equal;
        drawnow;
    end

    %% ---------- Nearest neighbours ----------
    if useGPU
        gTrans = gpuArray(TransformedPoints);
        gDistMat = pdist2(gTrans, gStationaryPoints, 'euclidean');
        [gDist, gIdx] = min(gDistMat, [], 2);
        dist     = gather(gDist);
        targetid = gather(gIdx);
        clear gTrans gDistMat gDist gIdx;
    else
        if useKDTree
            [targetid, dist] = knnsearch(KDTree, TransformedPoints);
        else
            [targetid, dist] = knnsearch(StationaryPoints, TransformedPoints, ...
                                         'NSMethod','kdtree');
        end
    end

    if ~isempty(Options.MovingLandMarks)
        % Landmark mode: one-to-one pairing
        templateid_unique = (1:numPtsMove).';
        targetid_unique   = templateid_unique;
        U                 = StationaryPoints;
    else
        % Full ICP mode: choose at most one moving point per stationary point (closest)
        bestDist = inf(numPtsStat,1);
        bestTemp = zeros(numPtsStat,1,'uint32');

        for t = 1:numPtsMove
            tgt = targetid(t);   % index into StationaryPoints
            d   = dist(t);
            if d < bestDist(tgt)
                bestDist(tgt) = d;
                bestTemp(tgt) = t;
            end
        end

        validTargets      = bestTemp > 0;
        templateid_unique = double(bestTemp(validTargets));  % moving indices
        targetid_unique   = find(validTargets);              % stationary indices

        % All correspondences (for cost + centroid)
        U = StationaryPoints(targetid,:);
    end

    %% ---------- Weightings ----------
    wList = {};

    if Options.UseDistance == 1
        w_dist = rescale(dist(templateid_unique));
        wList{end+1} = w_dist; %#ok<AGROW>
    end

    if Options.UseNormal == 1 && isempty(Options.MovingLandMarks)
        if usePCNormals
            pcMove = pointCloud(TransformedPoints);
            MovingNormal = pcnormals(pcMove);
        else
            norm_TR = triangulation(MovingTR.ConnectivityList, TransformedPoints);
            MovingNormal = vertexNormal(norm_TR);
        end

        w_norm = dot(StationaryNormal(targetid_unique,:), ...
                     MovingNormal(templateid_unique,:), 2);
        wList{end+1} = w_norm; %#ok<AGROW>
    end

    if Options.UseCurvature == 1 && isempty(Options.MovingLandMarks)
        [~,~,MovingCurve] = get_curvature(TransformedPoints, curvRadiusMove);
        w_curve = 1 - rescale(abs(StationaryCurve(targetid_unique) - ...
                                  MovingCurve(templateid_unique)));
        wList{end+1} = w_curve; %#ok<AGROW>
    end

    if isempty(wList)
        weightsMean = ones(numel(templateid_unique),1);
    else
        Wmat = cat(2, wList{:});
        weightsMean = mean(Wmat, 2, 'omitnan');
    end

    % Boundary rejection (only sensible when using full Stationary mesh)
    if Options.IgnoreBoundary == 1 && isempty(Options.StationaryLandMarks)
        tarBoundary = ismember(targetid_unique, BoundryPoints);
        weightsMean = weightsMean .* ~tarBoundary;
    end

    weightsVector = zeros(numPtsMove,1);
    weightsVector(templateid_unique) = weightsMean;

    %% ---------- Transform estimation: Point vs Plane ----------
    if strcmpi(Options.Minimisation, 'Plane') ...
            && Options.UseNormal == 1 ...
            && isempty(Options.MovingLandMarks)

        % Point-to-Plane ICP: A*h = b, h = [wx wy wz tx ty tz]^T
        % n_i: normal at stationary point (target)
        % p_i: transformed moving point
        % q_i: stationary point (target)
        p = TransformedPoints(templateid_unique,:);   % Ncorr x 3
        q = StationaryPoints(targetid_unique,:);      % Ncorr x 3
        n = StationaryNormal(targetid_unique,:);      % Ncorr x 3

        w = weightsVector(templateid_unique);
        w = w / (sum(w) + eps); % normalise weights

        % cross(p, n) for rotation part
        c = cross(p, n, 2);     % Ncorr x 3

        % A: [c, n] (Ncorr x 6), weighted
        A = [c, n];
        A = bsxfun(@times, A, w);

        % b: n·(q - p), weighted
        diff = q - p;
        b = sum(n .* diff, 2);
        b = b .* w;

        % Solve for small twist h
        h_vec = A \ b;          % 6 x 1
        wx = h_vec(1); wy = h_vec(2); wz = h_vec(3);
        tx = h_vec(4); ty = h_vec(5); tz = h_vec(6);

        % Small-angle rotation (Rodrigues approximation)
        theta = norm([wx wy wz]);
        if theta < 1e-12
            dR = eye(3);
        else
            k = [wx wy wz] / theta;
            K = [   0   -k(3)  k(2);
                  k(3)   0   -k(1);
                 -k(2)  k(1)   0  ];
            dR = eye(3) + sin(theta)*K + (1-cos(theta))*(K*K);
        end
        dT = [tx ty tz];

        % Update global transform incrementally (dR applied in moving frame)
        R_mat = dR * R_mat;
        Trans_vec = dR * Trans_vec.' + dT.';   % column vector math
        Trans_vec = Trans_vec.';              % back to row 1x3

    else
        % ---------- Point-to-Point ICP (Kabsch) ----------
        Moving_centroid = mean(TransformedPoints);
        Moving_PD       = TransformedPoints - Moving_centroid;
        Moving_PD       = Moving_PD .* weightsVector;

        Stationary_centroid = mean(U);
        Stationary_PD       = U - Stationary_centroid;

        N = Moving_PD' * Stationary_PD;    % 3x3 covariance

        [u,~,v] = svd(N);                  % SVD
        R_mat   = u * v';                  % rotation
        Trans_vec = Stationary_centroid - Moving_centroid * R_mat;
    end

    %% ---------- Update X and error ----------
    Xn_1 = X;
    X    = [R_mat; Trans_vec];

    % Weighted cost (still point-based; good diagnostic for both modes)
    A_pts = TransformedPoints .* weightsVector;
    B_pts = U              .* weightsVector;
    E(GlobalCount) = norm((A_pts * R_mat + Trans_vec) - B_pts, 'fro').^2;

    %% ---------- Degeneracy check ----------
    if size(unique(X, 'rows'),1) == 1
        error_check = 1;
        break
    end

    %% ---------- Save cumulative transforms ----------
    R_list{GlobalCount} = R_mat;
    T_list{GlobalCount} = Trans_vec;

    %% ---------- Update global moving point cloud ----------
    if isequal(size(Trans_vec), [1 3])
        MovingPoints = (MovingPoints * R_mat) + Trans_vec;
    else
        break
    end

    %% ---------- Loop bookkeeping ----------
    GlobalCount = GlobalCount + 1;
end

%% ---------- Final visualisation ----------
if Options.ShowPlots == 1
    clf
    patch('Faces', MovingTR.ConnectivityList,    'Vertices', MovingPoints, ...
          'facecolor','b', 'EdgeColor','none', 'FaceAlpha',0.5);
    hold on
    patch('Faces', StationaryTR.ConnectivityList,'Vertices', StationaryTR.Points, ...
          'facecolor','r', 'EdgeColor','none', 'FaceAlpha',0.8);
    material dull;
    light;
    grid on;
    xlabel('x'); ylabel('y'); zlabel('z');
    view([5,70]);
    axis equal manual;
    ax = gca;
    ax.GridLineStyle = 'none';
    ax.Color = [.8 .8 .8];
    legend('Moving', 'Stationary', 'Location','best')
    drawnow;
end

%% ---------- Outputs ----------
StiffMovedSTL = triangulation(MovingTR.ConnectivityList, MovingPoints);

E(any(isnan(E),2),:) = [];

% Trim unused transform slots
emptyR = cellfun(@isempty, R_list);
R_list(emptyR) = [];
T_list(emptyR) = [];

% Only compute cumulative transform if we actually have any increments
if ~isempty(R_list)
    [R,T] = cumulative_transformation(R_list, T_list);
    % (R,T overwrite the defaults defined at the top)
end