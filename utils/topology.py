def simulate_star_topology(
    node_count,
    bandwidth_limits=None,
    latencies=None,
    default_bandwidth="10M",
    default_latency=50,
):
    if node_count < 2:
        raise ValueError("Include at least one client and a server.")

    if bandwidth_limits is None:
        bandwidth_limits = [float(default_bandwidth[:-1])] * (node_count - 1)
    if latencies is None:
        latencies = [default_latency] * (node_count - 1)

    topology = []
    center_node = 0

    for node in range(1, node_count):
        bandwidth = bandwidth_limits[node - 1]
        latency = latencies[node - 1]
        upload_time = (10 * 8 * 1e6) / (
            bandwidth * 1e6
        ) + latency / 1e3  # 10 MB at Mbps

        topology.append(
            {
                "src": node,
                "dst": center_node,
                "bandwidth": f"{bandwidth:.2f} Mbps",
                "latency": f"{latency:.2f} ms",
                "upload_time": f"{upload_time:.4f} s",
            }
        )

    for node in range(1, node_count):
        bandwidth = bandwidth_limits[node - 1]
        latency = latencies[node - 1]
        download_time = (10 * 8 * 1e6) / (bandwidth * 1e6) + latency / 1e3
        topology.append(
            {
                "src": center_node,
                "dst": node,
                "bandwidth": f"{bandwidth:.2f} Mbps",
                "latency": f"{latency:.2f} ms",
                "upload_time": f"{download_time:.4f} s",
            }
        )

    return {
        "topology": topology,
        "summary": f"Simulated a star topology with {node_count} nodes.",
    }
