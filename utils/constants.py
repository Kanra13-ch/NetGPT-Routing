# constants.py
FIXED_INSTRUCTION = (
    "You are an agent for federated learning task planning. "
    "Based on the task objective and completed steps, choose the next tool to use "
    "and provide its required arguments."
)
AVAILABLE_TOOLS_TEXT = """\
initialize_nodes(node_count, model_class, dataset_name)
simulate_topology(node_count, bandwidth_limits, latencies)
train_local_models(nodes, dataset, epochs, batch_size, learning_rate)
train_local_models_fedprox(nodes, dataset, global_model, mu, epochs, batch_size, learning_rate)
train_local_models_secure_agg(nodes, dataset, epochs, batch_size, learning_rate)
aggregate_global_model(local_models, weights, nodes, dataset, topology)
aggregate_global_model_krum(local_models, num_selected, nodes, dataset, topology)
aggregate_global_model_median(local_models, nodes, dataset, topology)
aggregate_global_model_secure_agg(local_models, nodes, dataset, topology)
finish()"""
