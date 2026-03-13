#include <iostream>
#include <vector>
#include <random>
#include <queue>
#include <cmath>
#include <climits>
#include <chrono> 
#include <algorithm>

using namespace std;
using namespace std::chrono;

// ==========================================
// GLOBALS & TYPES
// ==========================================
const int UP = 0;
const int DOWN = 1;
const int LEFT = 2;
const int RIGHT = 3;
const int ACTIONS = 4;

int dr[] = {-1, 1, 0, 0}; 
int dc[] = {0, 0, -1, 1};

using q_tab = vector<vector<vector<vector<double>>>>;
using dist_tab = vector<vector<vector<int>>>;
using par_tab = vector<vector<vector<vector<int>>>>;
using a_node = pair<int, vector<int>>;

struct rl_cfg {
    double alpha;  // Learning rate
    double gamma;  // Discount factor
    double eps;  //  rate of exploration
    int ep_max;  // max episodes to train
    int step_max; //max steps allowed
};

// ==========================================
// MAP UTILS
// ==========================================
void print_map(vector<vector<int>> map, const vector<pair<int, int>>& path) {
    for (int i = 0; i < path.size(); i++) {
        int r = path[i].first;
        int c = path[i].second;
        int tile = map[r][c];
        
        if (tile != 100 && tile != 8 && tile != 9) { 
            map[r][c] = 7; 
        }
    }

    for (int r = 0; r < map.size(); r++) {
        for (int c = 0; c < map[r].size(); c++) {
            int cell = map[r][c];
            
            if (cell == 1) { cout << ". "; } //road
            else if (cell == 5) { cout << "% "; } //swamp
            else if (cell == -1) { cout << "# "; } //wall
            else if (cell == 8) { cout << "K "; } // key
            else if (cell == 9) { cout << "D "; } // door
            else if (cell == 100) { cout << "E "; } //exit
            else if (cell == 7) { cout << "* "; } //path
            else { cout << "? "; }
        }
        cout << '\n';
    }
}

// ==========================================
// RL COMPONENTS
// ==========================================
rl_cfg set_cfg() {
    rl_cfg cfg;
    cfg.alpha = 0.1;
    cfg.gamma = 1.0;
    cfg.eps = 0.1;
    cfg.ep_max = 6000;
    cfg.step_max = 200;
    return cfg;
}

q_tab init_q(int rows, int cols) {
    return q_tab(rows, vector<vector<vector<double>>>(cols, vector<vector<double>>(2, vector<double>(ACTIONS, 150.0))));
}

double get_max_q(const q_tab& q, int r, int c, int k) {
    double max_val = q[r][c][k][0];
    for (int i = 1; i < ACTIONS; i++) {
        if (q[r][c][k][i] > max_val) { 
            max_val = q[r][c][k][i]; 
        }
    }
    return max_val;
}

int pick_move(const q_tab& q, int r, int c, int k, double eps, mt19937& gen, uniform_real_distribution<>& rand_prob, uniform_int_distribution<>& rand_act) {
    if (rand_prob(gen) < eps) {
        return rand_act(gen);
    } 
    
    int best_act = 0;
    double best_val = q[r][c][k][0];
    
    for (int i = 1; i < ACTIONS; i++) {
        if (q[r][c][k][i] > best_val) { 
            best_val = q[r][c][k][i]; 
            best_act = i; 
        }
    }
    return best_act;
}

double sim_step(int& nr, int& nc, int r, int c, int& nk, const vector<vector<int>>& map) {
    int rows = map.size();
    int cols = map[0].size();
    
    bool out_bounds = (nr < 0 || nr >= rows || nc < 0 || nc >= cols);
    
    if (out_bounds || map[nr][nc] == -1) {
        nr = r; 
        nc = c; 
        return -10.0;
    }

    int tile = map[nr][nc];
    
    if (tile == 9) {
        if (nk == 0) {
            nr = r; 
            nc = c;
            return -10.0;
        }
        return -1.0; 
    } 
    else if (tile == 8) { 
        nk = 1; 
        return -1.0; 
    } 
    else if (tile == 100) { return 100.0; } 
    else if (tile == 5) { return -5.0; } 
    
    return -1.0; 
}

// ==========================================
// RL CORE
// ==========================================
q_tab train_rl(const vector<vector<int>>& map) {
    rl_cfg cfg = set_cfg();
    q_tab q = init_q(map.size(), map[0].size());

    random_device rd; 
    mt19937 gen(rd()); 
    uniform_int_distribution<> rand_act(0, 3);
    uniform_real_distribution<> rand_prob(0.0, 1.0); 

    for (int ep = 0; ep < cfg.ep_max; ep++) {
        int r = 0;
        int c = 0;
        int k = 0; 
        
        for (int step = 0; step < cfg.step_max; step++) {
            
            int act = pick_move(q, r, c, k, cfg.eps, gen, rand_prob, rand_act);

            int nr = r + dr[act];
            int nc = c + dc[act];
            int nk = k; 

            double reward = sim_step(nr, nc, r, c, nk, map);

            double fut_val = get_max_q(q, nr, nc, nk);
            double cur_val = q[r][c][k][act];
            
            double learned = reward + (cfg.gamma * fut_val) - cur_val;
            q[r][c][k][act] += (cfg.alpha * learned);
            
            r = nr; 
            c = nc; 
            k = nk;
            
            if (reward == 100) {
                break;
            }
        }
    }
    return q;
}

void test_rl(const vector<vector<int>>& map, const q_tab& q) {
    int r = 0;
    int c = 0;
    int k = 0;
    int cost = 0;
    
    vector<pair<int, int>> path;
    path.push_back({r, c});
    
    mt19937 dummy_gen; 
    uniform_real_distribution<> dummy_prob;
    uniform_int_distribution<> dummy_act;

    while (map[r][c] != 100 && cost < 100) {
        
        int act = pick_move(q, r, c, k, 0.0, dummy_gen, dummy_prob, dummy_act);
        
        r += dr[act]; 
        c += dc[act];
        path.push_back({r, c});
        
        int tile = map[r][c];
        if (tile == 8) { 
            k = 1; 
        }
        
        if (tile == 100 || tile == 8 || tile == 9) {
            cost += 1; 
        } else {
            cost += tile;
        }
    }
    
    print_map(map, path);
    cout << "RL AI Energy Cost: " << cost << '\n';
}

// A* CORE

int manhattan(int r1, int c1, int r2, int c2) {
    return abs(r1 - r2) + abs(c1 - c2);
}

void draw_astar(const vector<vector<int>>& map, const par_tab& par, int end_r, int end_c, int end_k, int cost) {
    vector<pair<int, int>> path;
    int r = end_r;
    int c = end_c;
    int k = end_k;
    
    while (r != -1) {
        path.push_back({r, c});
        vector<int> prev = par[r][c][k];
        r = prev[0]; 
        c = prev[1]; 
        k = prev[2];
    }
    
    reverse(path.begin(), path.end());
    print_map(map, path);
    cout << "A* Pathfinder Energy Cost: " << cost << '\n';
}

void run_astar(const vector<vector<int>>& map, int dest_r, int dest_c) {
    int rows = map.size();
    int cols = map[0].size();

    dist_tab dist(rows, vector<vector<int>>(cols, vector<int>(2, INT_MAX)));
    par_tab par(rows, vector<vector<vector<int>>>(cols, vector<vector<int>>(2, {-1, -1, -1})));
    priority_queue<a_node, vector<a_node>, greater<a_node>> pq;

    dist[0][0][0] = 0; 
    int start_h = manhattan(0, 0, dest_r, dest_c); 
    pq.push({start_h, {0, 0, 0, 0}});

    int end_r = -1;
    int end_c = -1;
    int end_k = -1;
    int total_cost = 0;

    while (!pq.empty()) {
        int f_cost = pq.top().first;
        vector<int> state = pq.top().second;
        pq.pop();

        int g_cost = state[0];
        int r = state[1];
        int c = state[2];
        int k = state[3];

        if (map[r][c] == 100) {
            end_r = r; 
            end_c = c; 
            end_k = k;
            total_cost = g_cost; 
            break;
        }

        if (g_cost > dist[r][c][k]) {
            continue;
        }

        for (int i = 0; i < 4; i++) {
            int nr = r + dr[i];
            int nc = c + dc[i];

            bool out_bounds = (nr < 0 || nr >= rows || nc < 0 || nc >= cols);

            if (!out_bounds && map[nr][nc] != -1) {
                int tile = map[nr][nc];
                int nk = k;         
                int step_cost = 1;     

                if (tile == 9 && nk == 0) {
                    continue; 
                } 
                else if (tile == 8) { 
                    nk = 1; 
                }
                else if (tile == 5) { 
                    step_cost = 5; 
                }

                int ng_cost = g_cost + step_cost;
                
                if (ng_cost < dist[nr][nc][nk]) {
                    dist[nr][nc][nk] = ng_cost;
                    par[nr][nc][nk] = {r, c, k}; 
                    
                    int h = manhattan(nr, nc, dest_r, dest_c); 
                    int nf_cost = ng_cost + h;
                    
                    pq.push({nf_cost, {ng_cost, nr, nc, nk}});
                }
            }
        }
    }

    draw_astar(map, par, end_r, end_c, end_k, total_cost);
}

// MAIN
int main() {
    vector<vector<int>> map = {
        { 1,  1, -1,  9, 100},
        { 1,  1, -1,  1,   1}, 
        { 8,  1, -1,  1,   5}, 
        {-1,  1, -1, -1,   1},
        {-1,  1,  1,  1,   1}
    };

    cout << "CHALLENGER 1: RL AI \n\n";
    
    auto start_rl = high_resolution_clock::now();
    q_tab brain = train_rl(map);
    test_rl(map, brain);
    auto end_rl = high_resolution_clock::now();
    
    auto time_rl = duration_cast<milliseconds>(end_rl - start_rl);
    cout << "-> Time taken: " << time_rl.count() << " ms\n\n";

    cout << "CHALLENGER 2: A* SEARCH  \n\n";
    
    auto start_astar = high_resolution_clock::now();
    run_astar(map, 0, 4); 
    auto end_astar = high_resolution_clock::now();
    
    auto time_astar = duration_cast<microseconds>(end_astar - start_astar); 
    cout << "-> Time taken: " << time_astar.count() << " microseconds (us)\n";


    return 0;
}