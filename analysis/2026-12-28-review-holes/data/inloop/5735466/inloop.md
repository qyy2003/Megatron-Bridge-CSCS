# In-loop codec runs

## train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-xdcXef-lk5alag2-gdp2-max1000-screen-from500 (/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-xdcXef-lk5alag2-gdp2-max1000-screen-from500; 8 rank files, steps 502-600)

| steps | kind | values | bits | e_A | e_G | e_O shadow | e_O 1-step | d_noise | e_O/d_noise |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 501-600 | all | 518062080 | 0.000 | 0.000 | 0.802 | 0.689 | 0.740 | 0.470 | 1.576 |
| 501-600 | eh_proj | 2097152 | 0.000 | 0.000 | 0.415 | 0.704 | 0.721 | 0.448 | 1.607 |
| 501-600 | mlp.linear_fc1 | 176160768 | 0.000 | 0.000 | 0.889 | 0.658 | 0.707 | 0.440 | 1.606 |
| 501-600 | mlp.linear_fc2 | 88080384 | 0.000 | 0.000 | 0.878 | 0.690 | 0.734 | 0.462 | 1.591 |
| 501-600 | mtp_model_layer.mlp.linear_fc1 | 7340032 | 0.000 | 0.000 | 0.400 | 0.625 | 0.641 | 0.388 | 1.654 |
| 501-600 | mtp_model_layer.mlp.linear_fc2 | 3670016 | 0.000 | 0.000 | 0.419 | 0.681 | 0.708 | 0.443 | 1.597 |
| 501-600 | mtp_model_layer.self_attention.linear_proj | 2097152 | 0.000 | 0.000 | 0.280 | 0.664 | 0.679 | 0.416 | 1.635 |
| 501-600 | mtp_model_layer.self_attention.linear_qkv#0 | 2097152 | 0.000 | 0.000 | 0.432 | 0.705 | 0.757 | 0.507 | 1.493 |
| 501-600 | mtp_model_layer.self_attention.linear_qkv#1 | 2097152 | 0.000 | 0.000 | 0.491 | 0.667 | 0.695 | 0.449 | 1.547 |
| 501-600 | mtp_model_layer.self_attention.linear_qkv#2 | 524288 | 0.000 | 0.000 | 0.531 | 0.738 | 0.784 | 0.509 | 1.539 |
| 501-600 | mtp_model_layer.self_attention.linear_qkv#3 | 524288 | 0.000 | 0.000 | 0.306 | 0.684 | 0.690 | 0.415 | 1.663 |
| 501-600 | self_attention.in_proj | 151584768 | 0.000 | 0.000 | 0.781 | 0.692 | 0.754 | 0.482 | 1.564 |
| 501-600 | self_attention.linear_proj | 12582912 | 0.000 | 0.000 | 0.265 | 0.723 | 0.772 | 0.498 | 1.549 |
| 501-600 | self_attention.linear_qkv#0 | 12582912 | 0.000 | 0.000 | 0.305 | 0.754 | 0.817 | 0.541 | 1.512 |
| 501-600 | self_attention.linear_qkv#1 | 12582912 | 0.000 | 0.000 | 0.361 | 0.730 | 0.785 | 0.514 | 1.527 |
| 501-600 | self_attention.linear_qkv#2 | 3145728 | 0.000 | 0.000 | 0.440 | 0.778 | 0.831 | 0.522 | 1.594 |
| 501-600 | self_attention.linear_qkv#3 | 3145728 | 0.000 | 0.000 | 0.186 | 0.722 | 0.754 | 0.451 | 1.672 |
| 501-600 | self_attention.out_proj | 37748736 | 0.000 | 0.000 | 1.020 | 0.758 | 0.806 | 0.531 | 1.519 |

