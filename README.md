# Exp - 6(AAI) - Solving a Stochastic Grid-World Markov Decision Process Using Value Iteration and Policy Iteration
## By 212223240185 VISHNU KM
## Date: 25-11-2026
```
NAME: VISHNU KM
REG NO: 212223240185
```
A compact Python implementation of two dynamic-programming methods for solving a stochastic grid-world Markov decision process (MDP):

- **Value Iteration**
- **Policy Iteration**

The program calculates the utility of each state and prints the resulting greedy policy.

## Why sequential decision problems matter

A **sequential decision problem** is one in which a decision made now affects what choices, rewards, and risks are available later. The objective is not simply to choose the action with the best immediate result; it is to choose actions that lead to the best *long-term* outcome despite uncertainty.

This grid world is a small example: moving toward the goal may be worthwhile, but a movement can drift unexpectedly toward the trap. The agent must therefore balance the immediate step cost, the chance of reaching the reward, and the risk of a future penalty.

Solving problems like this is important because many real systems operate through a sequence of connected decisions:

- **Robotics and navigation:** choosing safe routes while accounting for imperfect movement and obstacles.
- **Operations and logistics:** planning inventory, deliveries, and resources when demand and travel conditions are uncertain.
- **Finance:** weighing current returns against longer-term risk and future market outcomes.
- **Healthcare:** selecting treatments over time as a patient's condition and response evolve.
- **Reinforcement learning:** training an agent to act effectively from feedback rather than fixed instructions.

Value iteration and policy iteration provide principled ways to solve a Markov decision process (MDP). They evaluate both immediate rewards and expected future utility, producing a policy that tells an agent what action to take in each state. This makes them foundational techniques for planning under uncertainty.

## Mathematical formulation


| Symbol | Meaning |
| --- | --- |
| s| Current state |
| a | Action selected in state \(s\) |
| s'| Possible successor (next) state |
| R(s) | Immediate reward in state \(s\) |
| P(s' \| s, a) | Probability of reaching \(s'\) after taking \(a\) in \(s\). The vertical bar \| means “given.” |
| γ | Discount factor, which controls how much future rewards matter relative to immediate rewards. In this program, γ = 1.0. |

### Bellman optimality equation

The optimal utility of a state is its immediate reward plus the discounted expected utility of the best available action:

$$
V^{\star}(s) = R(s) + \gamma \max_{a \in A(s)} \sum_{s'} P(s' \mid s, a)V^{*}(s')
$$

### Value iteration update

Value iteration repeatedly applies the Bellman optimality update until successive utility values change by less than the chosen tolerance:

$$
V_{k+1}(s) = R(s) + \gamma \max_{a \in A(s)} \sum_{s'} P(s' \mid s, a)V_k(s')
$$

For this program, an intended action succeeds with probability \(0.8\), while the agent drifts left or right with probability \(0.1\) each. Therefore, the expected successor utility is:

$$
\sum_{s'} P(s' \mid s, a)V(s') =
0.8V(s_{\text{intended}}) +
0.1V(s_{\text{left}}) +
0.1V(s_{\text{right}})
$$

### Arbitrary initial policy
                expected_utility = (0.8 * U[sr_i, sc_i] + 
                                    0.1 * U[sr_l, sc_l] + 
                                    0.1 * U[sr_r, sc_r])
                action_values.append(expected_utility)
                
            U_next[r, c] = R[r, c] + gamma * max(action_values)
            delta = max(delta, abs(U_next[r, c] - U[r, c]))
            
    U = U_next
    if delta < epsilon:  # Threshold for convergence met
        break

# 5. Extract Optimal Policy
policy = {}
for r in range(rows):
    for c in range(cols):
        if (r, c) in terminals:
            policy[(r, c)] = 'GOAL' if (r, c) == (2,3) else 'TRAP'
            continue
        best_action = None
        best_val = -float('inf')
        for a in actions:
            intended, left, right = get_action_distribution(a)
            sr_i, sc_i = get_next_state(r, c, intended)
            sr_l, sc_l = get_next_state(r, c, left)
            sr_r, sc_r = get_next_state(r, c, right)
            val = 0.8 * U[sr_i, sc_i] + 0.1 * U[sr_l, sc_l] + 0.1 * U[sr_r, sc_r]
            if val > best_val:
                best_val = val
                best_action = a
        policy[(r, c)] = best_action

# 6. Format Outputs to Align with a visual 3x4 Grid Layout
```

print("--- Final Utility Table ---")
print(np.round(np.flipud(U), 3))

print("\n--- Extracted Policy Layout ---")
p_grid = np.empty((rows, cols), dtype=object)
for r in range(rows):
    for c in range(cols):
        p_grid[r, c] = policy[(r, c)]
print(np.flipud(p_grid))

```

## output
<img width="1101" height="256" alt="image" src="https://github.com/user-attachments/assets/e2c5b098-644b-4906-9c76-49af596025fe" />


## Result

Thus, the Grid-World MDP was successfully solved using Value Iteration. The optimal utilities and policy were obtained, guiding the agent toward the goal while avoiding the trap.
