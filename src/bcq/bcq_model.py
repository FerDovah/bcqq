import numpy as np
import tensorflow as tf
import copy

class DiscreteActor(tf.keras.Model):
    def __init__(self, action_dim, hidden_size=400, n_layers=2):
        super(DiscreteActor, self).__init__()
        self.d_layers = []
        # Input layer handled by build or first call
        self.d_layers.append(tf.keras.layers.Dense(hidden_size, activation='relu'))
        
        for _ in range(n_layers - 1):
            self.d_layers.append(tf.keras.layers.Dense(hidden_size, activation='relu'))
            
        self.d_layers.append(tf.keras.layers.Dense(action_dim))

    def call(self, state):
        x = state
        for layer in self.d_layers:
            x = layer(x)
        # Use tf.nn.log_softmax instead of a layer object
        return tf.nn.log_softmax(x, axis=1)


class DiscreteCritic(tf.keras.Model):
    def __init__(self, action_dim, hidden_size=400, n_layers=2):
        super(DiscreteCritic, self).__init__()
        
        # Q1 architecture
        self.q1_layers = []
        self.q1_layers.append(tf.keras.layers.Dense(hidden_size, activation='relu'))
        for _ in range(n_layers - 1):
            self.q1_layers.append(tf.keras.layers.Dense(hidden_size, activation='relu'))
        self.q1_layers.append(tf.keras.layers.Dense(action_dim))

        # Q2 architecture
        self.q2_layers = []
        self.q2_layers.append(tf.keras.layers.Dense(hidden_size, activation='relu'))
        for _ in range(n_layers - 1):
            self.q2_layers.append(tf.keras.layers.Dense(hidden_size, activation='relu'))
        self.q2_layers.append(tf.keras.layers.Dense(action_dim))

    def call(self, state):
        x1 = state
        for layer in self.q1_layers:
            x1 = layer(x1)
            
        x2 = state
        for layer in self.q2_layers:
            x2 = layer(x2)
            
        return x1, x2

    def q1(self, state):
        x1 = state
        for layer in self.q1_layers:
            x1 = layer(x1)
        return x1


class BCQClassical:
    def __init__(
        self, 
        state_dim, 
        action_dim, 
        device="cpu", 
        discount=0.99, 
        tau=0.005, 
        lmbda=0.75, 
        phi=0.05, 
        hidden_size=64,
        n_layers=2
    ):
        self.action_dim = action_dim
        self.discount = discount
        self.tau = tau
        
        # Initialize Actor
        self.actor = DiscreteActor(action_dim, hidden_size, n_layers)
        self.actor_optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
        
        # Initialize Critic
        self.critic = DiscreteCritic(action_dim, hidden_size, n_layers)
        self.critic_target = DiscreteCritic(action_dim, hidden_size, n_layers)
        self.critic_optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)

        # Build models with dummy input to initialize weights
        dummy_state = tf.zeros((1, state_dim))
        self.actor(dummy_state)
        self.critic(dummy_state)
        self.critic_target(dummy_state)
        
        # Hard copy weights to target
        self.critic_target.set_weights(self.critic.get_weights())

        # Print model summary
        self.actor.summary()
        self.critic.summary()

    def select_action(self, state, threshold=0.3):
        # Ensure state is shape (1, state_dim)
        state_t = tf.convert_to_tensor(state.reshape(1, -1), dtype=tf.float32)
        
        # Get Q values
        q1, q2 = self.critic(state_t)
        q = tf.minimum(q1, q2)
        
        # Get Imitation probabilities
        log_imt = self.actor(state_t)
        imt = tf.exp(log_imt)
        
        # Create mask
        # imt / max(imt) > threshold
        max_imt = tf.reduce_max(imt, axis=1, keepdims=True)
        mask = tf.cast((imt / max_imt) > threshold, tf.float32)
        
        # Mask actions (add large negative number to masked actions)
        masked_q = (mask * q) + ((1. - mask) * -1e8)
        
        action = tf.argmax(masked_q, axis=1).numpy()[0]
        return action

    @tf.function
    def train_step(self, states, actions, next_states, rewards, not_dones):
        
        # --- Compute Target Q ---
        with tf.GradientTape() as tape: 
            q1_target, q2_target = self.critic_target(next_states)
            
            # Actor probabilities
            log_imt = self.actor(next_states)
            imt = tf.exp(log_imt)
            
            # Mask logic
            max_imt = tf.reduce_max(imt, axis=1, keepdims=True)
            mask = tf.cast((imt / max_imt) > 0.3, tf.float32)
            
            # Calculate Min Q over targets
            min_q_target = tf.minimum(q1_target, q2_target)
            
            # Mask invalid actions
            masked_target_q = (mask * min_q_target) + ((1. - mask) * -1e8)
            
            # Select best action from permitted actions
            next_action = tf.argmax(masked_target_q, axis=1)
            
            # Gather Q values for next action
            next_action_one_hot = tf.one_hot(next_action, self.action_dim)
            
            target_q1_val = tf.reduce_sum(q1_target * next_action_one_hot, axis=1, keepdims=True)
            target_q2_val = tf.reduce_sum(q2_target * next_action_one_hot, axis=1, keepdims=True)
            
            target_q = tf.minimum(target_q1_val, target_q2_val)
            y = rewards + (not_dones * self.discount * target_q)

        # --- Update Critic ---
        with tf.GradientTape() as tape:
            current_q1, current_q2 = self.critic(states)
            
            # Gather Q values for taken actions
            actions = tf.cast(actions, tf.int32)
            actions_one_hot = tf.one_hot(tf.squeeze(actions), self.action_dim)
            
            q1_val = tf.reduce_sum(current_q1 * actions_one_hot, axis=1, keepdims=True)
            q2_val = tf.reduce_sum(current_q2 * actions_one_hot, axis=1, keepdims=True)
            
            # FIX: Reduce mean to get a scalar loss instead of a vector
            loss_q1 = tf.reduce_mean(tf.keras.losses.MSE(y, q1_val))
            loss_q2 = tf.reduce_mean(tf.keras.losses.MSE(y, q2_val))
            critic_loss = loss_q1 + loss_q2

        critic_grads = tape.gradient(critic_loss, self.critic.trainable_variables)
        self.critic_optimizer.apply_gradients(zip(critic_grads, self.critic.trainable_variables))

        # --- Update Actor (Behavior Cloning) ---
        with tf.GradientTape() as tape:
            log_probs = self.actor(states)
            # NLL Loss: - sum(log_prob * selected_action)
            selected_log_probs = tf.reduce_sum(log_probs * actions_one_hot, axis=1)
            actor_loss = -tf.reduce_mean(selected_log_probs)

        actor_grads = tape.gradient(actor_loss, self.actor.trainable_variables)
        self.actor_optimizer.apply_gradients(zip(actor_grads, self.actor.trainable_variables))

        # --- Polyak Update ---
        for target_var, source_var in zip(self.critic_target.trainable_variables, self.critic.trainable_variables):
            target_var.assign(self.tau * source_var + (1.0 - self.tau) * target_var)

        return critic_loss, actor_loss

    def train(self, replay_buffer, iterations, batch_size=100):
        losses = []
        for it in range(iterations):
            s, a, ns, r, nd = replay_buffer.sample(batch_size)
            
            s = tf.convert_to_tensor(s, dtype=tf.float32)
            a = tf.convert_to_tensor(a, dtype=tf.int32)
            ns = tf.convert_to_tensor(ns, dtype=tf.float32)
            r = tf.convert_to_tensor(r, dtype=tf.float32)
            nd = tf.convert_to_tensor(nd, dtype=tf.float32)

            c_loss, a_loss = self.train_step(s, a, ns, r, nd)
            losses.append((c_loss.numpy(), a_loss.numpy()))
            
        return np.mean(losses, axis=0)