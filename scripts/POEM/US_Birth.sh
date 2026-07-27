export CUDA_VISIBLE_DEVICES=1

model_name=POEM
seq_len=96
label_len=$((seq_len / 2))
window_stride_div=2
channel_ind=0

mkdir -p log_POEM_best_seed2026

pred_lens=(96 192 336 720)

for pred_len in "${pred_lens[@]}"
do
    case "$pred_len" in
        96)
            e_layers=1
            learning_rate=0.0024
            dropout=0.0
            d_model=1024
            window_len=24
            mlp_layer=2
            seed=2026
            ;;
        192)
            e_layers=1
            learning_rate=0.0036
            dropout=0.0
            d_model=1024
            window_len=24
            mlp_layer=2
            seed=2026
            ;;
        336)
            e_layers=1
            learning_rate=0.0036
            dropout=0.0
            d_model=1024
            window_len=24
            mlp_layer=1
            seed=2026
            ;;
        720)
            e_layers=1
            learning_rate=0.0036
            dropout=0.0
            d_model=1024
            window_len=24
            mlp_layer=2
            seed=2026
            ;;
        *)
            echo "Unsupported pred_len: $pred_len"
            continue
            ;;
    esac

    window_stride=$((window_len / window_stride_div))

    existing_log=$(ls log_POEM_best_seed2026/POEM_US_Birth_${seq_len}_${pred_len}_seed${seed}_el${e_layers}_lr${learning_rate}_dp${dropout}_dm${d_model}_wl${window_len}_ws${window_stride}_ml${mlp_layer}_*.log 2>/dev/null | head -n 1)

    if [ -n "$existing_log" ]; then
        echo "Skipping: seq_len=$seq_len, pred_len=$pred_len, e_layers=$e_layers, lr=$learning_rate, dropout=$dropout, d_model=$d_model, window_len=$window_len, window_stride=$window_stride, mlp_layer=$mlp_layer, seed=$seed"
        continue
    fi

    log_file="log_POEM_best_seed2026/POEM_US_Birth_${seq_len}_${pred_len}_seed${seed}_el${e_layers}_lr${learning_rate}_dp${dropout}_dm${d_model}_wl${window_len}_ws${window_stride}_ml${mlp_layer}_$(date +%Y%m%d_%H%M%S).log"
    echo "Running experiment, log file: $log_file"

    python -u run.py \
        --task_name long_term_forecast \
        --is_training 1 \
        --root_path ./dataset/US_Birth/ \
        --data_path us_births_dataset_1.csv \
        --model_id US_Birth_${seq_len}_${pred_len}_seed${seed}_el${e_layers}_lr${learning_rate}_dp${dropout}_dm${d_model}_wl${window_len}_ws${window_stride}_ml${mlp_layer} \
        --model $model_name \
        --data custom \
        --features M \
        --target channel_1 \
        --seq_len $seq_len \
        --label_len $label_len \
        --seed $seed \
        --pred_len $pred_len \
        --e_layers $e_layers \
        --d_layers 1 \
        --factor 3 \
        --enc_in 1 \
        --dec_in 1 \
        --c_out 1 \
        --des 'Exp' \
        --d_model $d_model \
        --n_heads 8 \
        --d_ff 256 \
        --dropout $dropout \
        --window_len $window_len \
        --window_stride $window_stride \
        --window_stride_div $window_stride_div \
        --evo_hidden $d_model \
        --prompt_dim $d_model \
        --channel_ind $channel_ind \
        --mlp_layer $mlp_layer \
        --learning_rate $learning_rate \
        --batch_size 32 \
        --train_epochs 50 \
        --patience 10 \
        --itr 1 > "$log_file" 2>&1
done
