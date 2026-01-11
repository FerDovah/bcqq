import numpy as np
import tensorflow as tf
import tensorflow_quantum as tfq
import cirq
from src.quantum.model import generate_model, generate_circuit, empty_circuits

class BCQQuantum:
    def __init__(
        self, 
        state_dim, 
        action_dim, 
        circuit_depth=2,
        epsilon_decay=0.99, 
        discount=0.99, 
        tau=0.005, 
        learning_rate=0.001,
        use_reuploading=True,
        trainable_scaling=True,
        trainable_output=True,
        output_factor=1.0
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.discount = discount
        self.tau = tau
        
        # --- Shared Circuit Topology ---
        qubits = [cirq.GridQubit(0, i) for i in range(state_dim)]
        self.qubits = qubits
        
        # Define Observables for Readout (Per action)
        # Using Z0*Z1, Z2*Z3 etc based on your QLearningCartpole logic
        self.readout_op = [
            cirq.Z(qubits[0]) * cirq.Z(qubits[1]),
            cirq.Z(qubits[2]) * cirq.Z(qubits[3])
        ]
        # Ensure we have enough ops for actions
        if len(self.readout_op) < action_dim:
             self.readout_op = [cirq.Z(qubits[i]) for i in range(action_dim)]

        # --- Helper to build a fresh QNN ---
        def build_qnn(target=False):
            circuit, param_dim, param_symbols, input_symbols = generate_circuit(
                state_dim, circuit_depth, qubits, use_reuploading=use_reuploading
            )
            
            model = generate_model(
                n_qubits=state_dim,
                n_layers=circuit_depth,
                circuit=circuit,
                num_params=param_dim,
                params=param_symbols,
                inputs=input_symbols,
                observables=self.readout_op,
                target=target,
                trainable_scaling=trainable_scaling,
                use_reuploading=use_reuploading,
                trainable_output=trainable_output,
                output_factor=output_factor
            )
            return model

        # --- Initialize Models ---
        self.actor = build_qnn(target=False)
        self.actor_optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

        self.critic_1 = build_qnn(target=False)
        self.critic_2 = build_qnn(target=False)
        
        self.critic_1_target = build_qnn(target=True)
        self.critic_2_target = build_qnn(target=True)
        
        self.critic_optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

        # Initialize weights
        self._hard_update(self.critic_1_target, self.critic_1)
        self._hard_update(self.critic_2_target, self.critic_2)

        # Print model summary
        self.actor.summary()
        self.critic_1.summary()
        self.critic_2.summary()

    def _hard_update(self, target, source):
        target.set_weights(source.get_weights())

    def _polyak_update(self, target, source):
        for t, s in zip(target.trainable_variables, source.trainable_variables):
            t.assign(self.tau * s + (1.0 - self.tau) * t)

    def select_action(self, state, threshold=0.3):
        # Prepare Input: [Empty Circuit, State Vector]
        state_t = tf.convert_to_tensor(state.reshape(1, -1), dtype=tf.float32)
        
        # Use standard helper for single item (int works fine here)
        empty_circ = empty_circuits(1) 
        inputs = [empty_circ, state_t]

        # Get Q values (Min of Q1, Q2)
        q1 = self.critic_1(inputs)
        q2 = self.critic_2(inputs)
        q = tf.minimum(q1, q2)

        # Get Actor Logits -> Probabilities
        actor_logits = self.actor(inputs)
        log_imt = tf.nn.log_softmax(actor_logits, axis=1)
        imt = tf.exp(log_imt)

        # Masking Logic
        max_imt = tf.reduce_max(imt, axis=1, keepdims=True)
        mask = tf.cast((imt / max_imt) > threshold, tf.float32)
        
        masked_q = (mask * q) + ((1. - mask) * -1e8)
        
        action = tf.argmax(masked_q, axis=1).numpy()[0]
        return action

    @tf.function
    def train_step(self, states, actions, next_states, rewards, not_dones):
        """
        states: (Batch, State_Dim)
        """
        # FIX: Handle dynamic batch size correctly in graph mode
        batch_size = tf.shape(states)[0]
        
        # Create one empty circuit tensor and tile it
        # This replaces empty_circuits(batch_size) which fails with symbolic tensors
        one_empty = tfq.convert_to_tensor([cirq.Circuit()]) 
        empty_circ = tf.tile(one_empty, [batch_size])
        
        # TFQ Inputs
        inputs_curr = [empty_circ, states]
        inputs_next = [empty_circ, next_states]
        
        # --- Compute Target Q ---
        with tf.GradientTape() as tape:
            q1_target = self.critic_1_target(inputs_next)
            q2_target = self.critic_2_target(inputs_next)
            
            # Actor probabilities (Next State)
            actor_logits_next = self.actor(inputs_next)
            log_imt = tf.nn.log_softmax(actor_logits_next, axis=1)
            imt = tf.exp(log_imt)
            
            # Mask
            max_imt = tf.reduce_max(imt, axis=1, keepdims=True)
            mask = tf.cast((imt / max_imt) > 0.3, tf.float32)
            
            # Min Q Target
            min_q_target = tf.minimum(q1_target, q2_target)
            masked_target_q = (mask * min_q_target) + ((1. - mask) * -1e8)
            
            next_action = tf.argmax(masked_target_q, axis=1)
            next_action_one_hot = tf.one_hot(next_action, self.action_dim)
            
            target_q1_val = tf.reduce_sum(q1_target * next_action_one_hot, axis=1, keepdims=True)
            target_q2_val = tf.reduce_sum(q2_target * next_action_one_hot, axis=1, keepdims=True)
            
            # Standard Double Q-Learning Target
            target_q = tf.minimum(target_q1_val, target_q2_val)
            y = rewards + (not_dones * self.discount * target_q)

        # --- Update Critics ---
        with tf.GradientTape() as tape:
            current_q1 = self.critic_1(inputs_curr)
            current_q2 = self.critic_2(inputs_curr)
            
            actions = tf.cast(actions, tf.int32)
            # Safe squeeze to handle (Batch, 1) or (Batch,)
            actions_squeezed = tf.squeeze(actions) 
            # If batch size is 1, squeeze reduces to scalar, reshape ensures 1D
            actions_squeezed = tf.reshape(actions_squeezed, [batch_size])
            
            actions_one_hot = tf.one_hot(actions_squeezed, self.action_dim)
            
            q1_val = tf.reduce_sum(current_q1 * actions_one_hot, axis=1, keepdims=True)
            q2_val = tf.reduce_sum(current_q2 * actions_one_hot, axis=1, keepdims=True)
            
            loss_q1 = tf.reduce_mean(tf.keras.losses.MSE(y, q1_val))
            loss_q2 = tf.reduce_mean(tf.keras.losses.MSE(y, q2_val))
            critic_loss = loss_q1 + loss_q2

        # Combine variables for both critics
        critic_vars = self.critic_1.trainable_variables + self.critic_2.trainable_variables
        critic_grads = tape.gradient(critic_loss, critic_vars)
        self.critic_optimizer.apply_gradients(zip(critic_grads, critic_vars))

        # --- Update Actor ---
        with tf.GradientTape() as tape:
            # Actor tries to maximize log probability of observed actions
            logits = self.actor(inputs_curr)
            log_probs = tf.nn.log_softmax(logits, axis=1)
            
            selected_log_probs = tf.reduce_sum(log_probs * actions_one_hot, axis=1)
            # Minimize NLL
            actor_loss = -tf.reduce_mean(selected_log_probs)

        actor_grads = tape.gradient(actor_loss, self.actor.trainable_variables)
        self.actor_optimizer.apply_gradients(zip(actor_grads, self.actor.trainable_variables))

        # --- Polyak Update ---
        self._polyak_update(self.critic_1_target, self.critic_1)
        self._polyak_update(self.critic_2_target, self.critic_2)

        return critic_loss, actor_loss

    def train(self, replay_buffer, iterations, batch_size=32):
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

    def save_weights(self, path_prefix):
        self.actor.save_weights(f"{path_prefix}_actor.h5")
        self.critic_1.save_weights(f"{path_prefix}_critic1.h5")

    def load_weights(self, path_prefix):
        self.actor.load_weights(f"{path_prefix}_actor.h5")
        self.critic_1.load_weights(f"{path_prefix}_critic1.h5")
        self.critic_2.load_weights(f"{path_prefix}_critic1.h5")