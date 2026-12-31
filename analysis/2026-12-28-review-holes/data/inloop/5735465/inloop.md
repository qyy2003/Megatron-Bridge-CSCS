# In-loop codec runs

## train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-xdcXef-lk5aheadlag2-gdp2-max1000-screen-from500 (/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-xdcXef-lk5aheadlag2-gdp2-max1000-screen-from500; 8 rank files, steps 502-600)

| steps | kind | values | bits | e_A | e_G | e_O shadow | e_O 1-step | d_noise | e_O/d_noise |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 501-600 | all | 518062080 | 0.000 | 0.000 | 1.177 | 0.252 | 0.276 | 0.445 | 0.619 |
| 501-600 | eh_proj | 2097152 | 0.000 | 0.000 | 1.042 | 0.282 | 0.293 | 0.376 | 0.779 |
| 501-600 | mlp.linear_fc1 | 176160768 | 0.000 | 0.000 | 1.177 | 0.230 | 0.248 | 0.412 | 0.602 |
| 501-600 | mlp.linear_fc2 | 88080384 | 0.000 | 0.000 | 1.231 | 0.247 | 0.274 | 0.440 | 0.624 |
| 501-600 | mtp_model_layer.mlp.linear_fc1 | 7340032 | 0.000 | 0.000 | 1.051 | 0.229 | 0.235 | 0.328 | 0.716 |
| 501-600 | mtp_model_layer.mlp.linear_fc2 | 3670016 | 0.000 | 0.000 | 1.016 | 0.287 | 0.298 | 0.402 | 0.743 |
| 501-600 | mtp_model_layer.self_attention.linear_proj | 2097152 | 0.000 | 0.000 | 1.060 | 0.290 | 0.303 | 0.333 | 0.911 |
| 501-600 | mtp_model_layer.self_attention.linear_qkv#0 | 2097152 | 0.000 | 0.000 | 1.067 | 0.286 | 0.300 | 0.450 | 0.666 |
| 501-600 | mtp_model_layer.self_attention.linear_qkv#1 | 2097152 | 0.000 | 0.000 | 1.026 | 0.240 | 0.246 | 0.389 | 0.634 |
| 501-600 | mtp_model_layer.self_attention.linear_qkv#2 | 524288 | 0.000 | 0.000 | 1.074 | 0.276 | 0.290 | 0.453 | 0.642 |
| 501-600 | mtp_model_layer.self_attention.linear_qkv#3 | 524288 | 0.000 | 0.000 | 1.049 | 0.271 | 0.284 | 0.326 | 0.869 |
| 501-600 | self_attention.in_proj | 151584768 | 0.000 | 0.000 | 1.121 | 0.256 | 0.279 | 0.470 | 0.592 |
| 501-600 | self_attention.linear_proj | 12582912 | 0.000 | 0.000 | 1.259 | 0.305 | 0.328 | 0.428 | 0.765 |
| 501-600 | self_attention.linear_qkv#0 | 12582912 | 0.000 | 0.000 | 1.295 | 0.346 | 0.376 | 0.511 | 0.736 |
| 501-600 | self_attention.linear_qkv#1 | 12582912 | 0.000 | 0.000 | 1.252 | 0.262 | 0.283 | 0.475 | 0.595 |
| 501-600 | self_attention.linear_qkv#2 | 3145728 | 0.000 | 0.000 | 1.278 | 0.362 | 0.400 | 0.467 | 0.855 |
| 501-600 | self_attention.linear_qkv#3 | 3145728 | 0.000 | 0.000 | 1.288 | 0.357 | 0.395 | 0.366 | 1.079 |
| 501-600 | self_attention.out_proj | 37748736 | 0.000 | 0.000 | 1.142 | 0.285 | 0.315 | 0.512 | 0.615 |

