import os
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description='Process some integers.')
    parser.add_argument('-n', type=int, default=208, help='num of gpus')

    parser.add_argument('--gb', type=int, default=2080, help='global batch size')
    parser.add_argument('--mb', type=int, default=2, help='micro batch size')

    parser.add_argument('--tp', type=int, default=4)
    parser.add_argument('--pp', type=int, default=4)

    parser.add_argument('--seq', type=int, default=8192, help='seq length')
    parser.add_argument('--dh', type=int, default=4096, help='hidden dim')

    parser.add_argument('--n_layer', type=int, default=6)
    parser.add_argument('--moe', action='store_true')
    parser.add_argument('--vpp', action='store_true')

    parser.add_argument('--n_experts', type=int, default=128)
    parser.add_argument('--ep', type=int, default=4)

    return parser.parse_args()

def main():
    args = parse_args()

    n_gpu = args.n

    global_batch_size = args.gb
    micro_batch_size = args.mb

    tp = args.tp
    pp = args.pp
    dp = n_gpu // tp // pp

    assert tp * dp * pp == n_gpu, 'tp * dp * pp must equal to n_gpu'

    seq = args.seq
    dh = args.dh

    print(f'global_batch_size: {global_batch_size}, micro_batch_size: {micro_batch_size}, n_gpu: {n_gpu}, tp: {tp}, dp: {dp}, pp: {pp}')

    assert args.n_layer % pp == 0, f'{args.n_layer} % {pp} != 0'
    num_layers_per_pipeline_stage = args.n_layer // pp

    # pp (send/recv of activations; which is of size bs * seq * dh) 
    # pp: activation * N_micro_batch * pp
    #     activation = micro_batch_size * seq * hidden_dim

    num_micro_batch = global_batch_size // dp // micro_batch_size

    seq_after_sequence_parallel = seq // tp

    # per-comm
    activation = micro_batch_size * seq_after_sequence_parallel * dh * 2 # forward + backward?

    # times of comm
    if not args.vpp:
        # continuous model chunk
        pp_num_element = activation * num_micro_batch
    else:
        # this assume only one chunk is per pipeline stage (so each device fully interleave)
        pp_num_element = activation * num_micro_batch * num_layers_per_pipeline_stage

    total_bits = pp_num_element * 16 # dtype: float16
    pp_comm_volume = total_bits / 1e9 / 8 # GB

    # dp (parameters all-reduce)(each layer, which is 2*layernorm + attn + mlp)

    ## TODO missing embedding parameter

    ## 2*layernorm
    ln = 2 * (dh + dh)  # (mean + bias)

    ## attn
    qkv_matrix = dh * 3 * dh + dh # bias
    attn_proj_matrix = dh * dh + dh # bias
    attn_proj_matrix = dh * dh + dh # bias
    attn_volume = (qkv_matrix + attn_proj_matrix) // tp

    mlp1_proj = dh * 4 * dh + 4 * dh # bias
    mlp2_proj = 4*dh * dh + dh # bias
    if not args.moe:
        ## mlp (dense)
        mlp_proj = mlp1_proj + mlp2_proj
        mlp_volume = mlp_proj // tp
    else:
        ## MoE 
        mlp_volume = (mlp1_proj + mlp2_proj) * args.n_experts // args.ep

    dp_num_element = num_layers_per_pipeline_stage * (attn_volume + mlp_volume + ln) 
    total_bits = dp_num_element * 16 # dtype: float16
    dp_comm_volume = total_bits / 1e9 / 8 # GB


    print(f'{pp_comm_volume=} GB, {dp_comm_volume=} GB; scale: {dp_comm_volume/pp_comm_volume}x')


    #expert = 4 * dh * dh * 2 * 32 * 2 / 1e9 # GB
    #print(f'expert size: {expert} GB')


if __name__ == "__main__":
    main()
