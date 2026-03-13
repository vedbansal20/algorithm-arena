#  Algorithm Arena: Reinforcement Learning vs. A\* Search:

A high-performance C++ simulation pitting a custom-built Machine Learning agent against a traditional Graph Theory algorithm. Both algorithms are dropped into a grid-based dungeon and must find the mathematically cheapest path to the exit while navigating swamps, collecting keys, and unlocking doors.

## The Core Concept

Instead of a simple 2D maze, this project utilizes a 3D State-Space Search (row, col, has_key). If the exit is blocked by a locked door, both algorithms must realize they need to walk away from the exit to find a key, and then backtrack to the door.

This project answers a classic computer science question: Is it better to teach an AI to learn a maze, or use pure math to solve it instantly?

##  Key Features

 1) Reinforcement Learning from Scratch:
 A custom Q-Learning agent built without external libraries (no TensorFlow/PyTorch). It learns the laws of physics entirely through trial, error, and the Bellman Equation.

2) Optimized A Pathfinder: A lightning-fast  search utilizing a Min-Heap Priority Queue and the Manhattan Distance heuristic.

3) Dynamic Terrain Costs: Algorithms evaluate energy costs, deciding whether it is cheaper to take a short path through a miserable swamp (cost: 5) or a long detour on a fast road (cost: 1).

4) Microsecond Benchmarking: Utilizes the C++ <chrono> library to pit the algorithms against each other in real-time.

##  The Contenders:

### Challenger 1: The RL AI (Q-Learning)

The agent is dropped into the maze completely blind. It explores the environment over 6,000 episodes, receiving punishments for hitting walls (-10) and rewards for finding the exit (+100). By the end of training, it has built a "brain" (a 4D Q-Table) mapping the perfect move from any possible state in the dungeon.

Strength: Adaptability. Once trained, if the maze changes slightly, it instantly knows the backup route without needing to recalculate.

### Challenger 2: A\* State-Space Search

It uses  mathematical logic to navigate through the maze, expanding nodes based on actual energy spent (g_cost) plus a guess of the remaining distance (h_cost).

Strength: Raw speed. It solves the maze in a fraction of a millisecond.

##  How to Run

1) Clone the repository and navigate to the folder.

2) Compile the C++ file using any modern compiler (C++11 or higher required for <chrono> and <random>):
    
    `g++ dungeon_solver.cpp -o solver`


3) Run the executable:

    `./solver`


## Expected Output
```
CHALLENGER 1: RL AI 

* . # D E 
* * # . * 
K * # . * 
# * # # * 
# * * * * 
RL AI Energy Cost: 16
-> Time taken: 79 ms

CHALLENGER 2: A* SEARCH  

* * # D E 
. * # . * 
K * # . * 
# * # # * 
# * * * * 
A* Pathfinder Energy Cost: 16
-> Time taken: 1582 microseconds (us)

```

