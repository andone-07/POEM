export CUDA_VISIBLE_DEVICES=1

model_name=POEM
seq_len=36
label_len=$((seq_len / 2))
window_stride_div=2
channel_ind=0

mkdir -p log_POEM_best_seed2026

pred_lens=(24 36 48 60)

for pred_len in "${pred_lens[@]}"
do
    case "$pred_len" in
        24)
            e_layers=1
            learning_rate=0.0036
            dropout=0.1
            d_model=128
            window_len=12
            mlp_layer=2
            seed=2026
            ;;
        36)
            e_layers=1
            learning_rate=0.0036
            dropout=0.1
            d_model=64
            window_len=12
            mlp_layer=2
            seed=2026
            ;;
        48)
            e_layers=1
            learning_rate=0.0036
            dropout=0.1
            d_model=64
            window_len=12
            mlp_layer=1
            seed=2026
            ;;
        60)
            e_layers=1
            learning_rate=0.0036
            dropout=0.3
            d_model=256
            window_len=12
            mlp_layer=2
            seed=2026
            ;;
        *)
            echo "Unsupported pred_len: $pred_len"
            continue
            ;;
    esac

    window_stride=$((window_len / window_stride_div))

    existing_log=$(ls log_POEM_best_seed2026/POEM_NN5_${seq_len}_${pred_len}_seed${seed}_el${e_layers}_lr${learning_rate}_dp${dropout}_dm${d_model}_wl${window_len}_ws${window_stride}_ml${mlp_layer}_*.log 2>/dev/null | head -n 1)

    if [ -n "$existing_log" ]; then
        echo "Skipping: seq_len=$seq_len, pred_len=$pred_len, e_layers=$e_layers, lr=$learning_rate, dropout=$dropout, d_model=$d_model, window_len=$window_len, window_stride=$window_stride, mlp_layer=$mlp_layer, seed=$seed"
        continue
    fi

    log_file="log_POEM_best_seed2026/POEM_NN5_${seq_len}_${pred_len}_seed${seed}_el${e_layers}_lr${learning_rate}_dp${dropout}_dm${d_model}_wl${window_len}_ws${window_stride}_ml${mlp_layer}_$(date +%Y%m%d_%H%M%S).log"
    echo "Running experiment, log file: $log_file"

    python -u run.py \
        --task_name long_term_forecast \
        --is_training 1 \
        --root_path ./dataset/NN5/ \
        --data_path nn5_daily_dataset.csv \
        --model_id NN5_${seq_len}_${pred_len}_seed${seed}_el${e_layers}_lr${learning_rate}_dp${dropout}_dm${d_model}_wl${window_len}_ws${window_stride}_ml${mlp_layer} \
        --model $model_name \
        --data custom \
        --features M \
        --target T111 \
        --seq_len $seq_len \
        --label_len $label_len \
        --seed $seed \
        --pred_len $pred_len \
        --e_layers $e_layers \
        --d_layers 1 \
        --factor 3 \
        --enc_in 111 \
        --dec_in 111 \
        --c_out 111 \
        --des 'Exp' \
        --d_model $d_model \
        --n_heads 8 \
        --d_ff 512 \
        --dropout $dropout \
        --window_len $window_len \
        --window_stride $window_stride \
        --window_stride_div $window_stride_div \
        --evo_hidden $d_model \
        --prompt_dim $d_model \
        --channel_ind $channel_ind \
        --mlp_layer $mlp_layer \
        --learning_rate $learning_rate \
        --batch_size 16 \
        --train_epochs 50 \
        --patience 10 \
        --itr 1 > "$log_file" 2>&1
done
