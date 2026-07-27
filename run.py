import argparse
import os
import torch
import torch.backends
from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from utils.print_args import print_args
import random
import numpy as np

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='POEM')

    # basic config
    parser.add_argument('--task_name', type=str, required=True, default='long_term_forecast',
                        choices=['long_term_forecast'],
                        help='task name')
    parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
    parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
    parser.add_argument('--model', type=str, required=True, default='POEM', choices=['POEM'],
                        help='model name')

    # data loader
    parser.add_argument('--data', type=str, required=True, default='ETTh1', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./data/ETT/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')
    parser.add_argument('--inverse', action='store_true', help='inverse output data', default=False)

    # imputation task
    parser.add_argument('--mask_rate', type=float, default=0.25, help='mask ratio')

    # anomaly detection task
    parser.add_argument('--anomaly_ratio', type=float, default=0.25, help='prior anomaly ratio (%%)')

    # model define
    parser.add_argument('--expand', type=int, default=2, help='reserved compatibility arg')
    parser.add_argument('--d_conv', type=int, default=4, help='reserved compatibility arg')
    parser.add_argument('--top_k', type=int, default=5, help='reserved compatibility arg')
    parser.add_argument('--num_kernels', type=int, default=6, help='reserved compatibility arg')
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--channel_independence', type=int, default=1,
                        help='reserved compatibility arg')
    parser.add_argument('--decomp_method', type=str, default='moving_avg',
                        help='method of series decompsition, only support moving_avg or dft_decomp')
    parser.add_argument('--use_norm', type=int, default=1, help='whether to use normalize; True 1 False 0')
    parser.add_argument('--down_sampling_layers', type=int, default=0, help='num of down sampling layers')
    parser.add_argument('--down_sampling_window', type=int, default=1, help='down sampling window size')
    parser.add_argument('--down_sampling_method', type=str, default=None,
                        help='down sampling method, only support avg, max, conv')
    parser.add_argument('--seg_len', type=int, default=96,
                        help='reserved compatibility arg')

    # optimization
    parser.add_argument('--num_workers', type=int, default=16, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=3, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
    parser.add_argument('--des', type=str, default='test', help='exp description')
    parser.add_argument('--loss', type=str, default='MSE', help='loss function')
    parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)

    # GPU
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--gpu_type', type=str, default='cuda', help='gpu type')  # cuda or mps
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')

    # de-stationary projector params
    parser.add_argument('--p_hidden_dims', type=int, nargs='+', default=[128, 128],
                        help='hidden layer dimensions of projector (List)')
    parser.add_argument('--p_hidden_layers', type=int, default=2, help='number of hidden layers in projector')

    # reproducibility
    parser.add_argument('--seed', type=int, default=2021, help="Randomization seed")

    # patching
    parser.add_argument('--patch_len', type=int, default=16, help='patch length')

    # GCN
    parser.add_argument('--node_dim', type=int, default=10, help='each node embbed to dim dimentions')
    parser.add_argument('--gcn_depth', type=int, default=2, help='')
    parser.add_argument('--gcn_dropout', type=float, default=0.3, help='')
    parser.add_argument('--propalpha', type=float, default=0.3, help='')
    parser.add_argument('--conv_channel', type=int, default=32, help='')
    parser.add_argument('--skip_channel', type=int, default=32, help='')

    parser.add_argument('--individual', action='store_true', default=False,
                        help='reserved compatibility arg')

    # routing
    parser.add_argument('--alpha', type=float, default=0.1, help='KNN for Graph Construction')
    parser.add_argument('--top_p', type=float, default=0.5, help='Dynamic Routing in MoE')
    parser.add_argument('--pos', type=int, choices=[0, 1], default=1, help='Positional Embedding. Set pos to 0 or 1')

    # spectral patching
    parser.add_argument('--n_patches', type=int, default=8, help='number of patches to segment the time series into')
    parser.add_argument('--n_fft', type=int, default=None, help='FFT window size (default: auto-derived from seq_len//8)')
    parser.add_argument('--patch_dim', type=int, default=16, help='dimension of each patch embedding')

    # POEM
    parser.add_argument('--window_len', type=int, default=24,
                        help='local window length for the POEM phase-correction estimator')
    parser.add_argument('--window_stride', type=int, default=12,
                        help='local window stride for the POEM phase-correction estimator')
    parser.add_argument('--evo_hidden', type=int, default=128,
                        help='hidden size of the local phase-correction representation in POEM')
    parser.add_argument('--prompt_dim', type=int, default=128,
                        help='dimension of the local phase-correction representation in POEM')
    parser.add_argument('--channel_ind', type=int, default=0,
                        help='POEM forecast horizon projection mode: 0 shared head, 1 per-channel heads')
    parser.add_argument('--window_stride_div', type=int, default=2,
                        help='number of phase lanes in the POEM local phase-correction estimator')
    parser.add_argument('--mlp_layer', type=int, default=1,
                        help='number of stacked MLP layers in the POEM phase-corrected temporal predictor')
    parser.add_argument('--phase_mark_dim', type=int, default=64,
                        help='timestamp projection dimension for POEM directional phase increment attention')
    parser.add_argument('--dpia_kappa_init', type=float, default=0.1,
                        help='initial positive scale for POEM directional phase increment attention; defaults to 1/sqrt(phase_mark_dim)')
    parser.add_argument('--enable_orbit_vis', action='store_true', default=False,
                        help='enable latent orbit visualization in POEM_vis during evaluation')
    parser.add_argument('--orbit_vis_method', type=str, default='pca', choices=['pca', 'tsne'],
                        help='dimensionality reduction method for latent orbit visualization')
    parser.add_argument('--orbit_vis_dim', type=int, default=2, choices=[2, 3],
                        help='target dimension for latent orbit visualization')
    parser.add_argument('--orbit_vis_save_dir', type=str, default='./visualization_outputs/orbit_vis',
                        help='output directory for latent orbit visualizations')
    parser.add_argument('--orbit_vis_sample_idx', type=int, default=0,
                        help='batch index to visualize in latent orbit plotting')
    parser.add_argument('--orbit_vis_node_idx', type=int, default=0,
                        help='node index to visualize; use -1 to average over all nodes')
    parser.add_argument('--orbit_vis_max_plots', type=int, default=1,
                        help='maximum number of orbit plots saved per run')
    parser.add_argument('--orbit_vis_tsne_perplexity', type=float, default=30.0,
                        help='t-SNE perplexity for latent orbit visualization')
    parser.add_argument('--orbit_vis_random_state', type=int, default=42,
                        help='random seed for PCA/t-SNE in latent orbit visualization')
    parser.add_argument('--orbit_vis_format', type=str, default='svg', choices=['png', 'svg', 'pdf'],
                        help='figure format for latent orbit visualization output')
    parser.add_argument('--orbit_vis_each_epoch', type=int, default=1, choices=[0, 1],
                        help='whether to aggregate one latent orbit trajectory per epoch during evaluation')
    parser.add_argument('--orbit_vis_show_points', type=int, default=0, choices=[0, 1],
                        help='whether to overlay sparse scatter points on top of the trajectory')
    parser.add_argument('--orbit_vis_point_stride', type=int, default=8,
                        help='stride for sparse points when orbit_vis_show_points=1')
    parser.add_argument('--orbit_vis_smooth_window', type=int, default=9,
                        help='moving-average window for smoothing trajectory display only')
    parser.add_argument('--orbit_vis_line_width', type=float, default=2.4,
                        help='line width for latent orbit trajectory rendering')
    parser.add_argument('--orbit_vis_point_size', type=float, default=14.0,
                        help='point size for sparse points and start/end markers')
    parser.add_argument('--orbit_vis_trajectory_alpha', type=float, default=0.24,
                        help='alpha for each trajectory when aggregating orbit visualizations across epochs')
    parser.add_argument('--orbit_vis_axis_margin', type=float, default=0.06,
                        help='relative margin around full orbit trajectories when setting axes')
    parser.add_argument('--orbit_vis_density_bins', type=int, default=220,
                        help='legacy aggregate-density parameter retained for compatibility')
    parser.add_argument('--orbit_vis_density_gamma', type=float, default=0.55,
                        help='legacy aggregate-density parameter retained for compatibility')
    parser.add_argument('--orbit_vis_density_clip_quantile', type=float, default=0.995,
                        help='legacy aggregate-density parameter retained for compatibility')
    parser.add_argument('--orbit_vis_density_smooth_sigma', type=float, default=2.0,
                        help='legacy aggregate-density parameter retained for compatibility')
    parser.add_argument('--orbit_vis_density_crop_threshold', type=float, default=0.02,
                        help='legacy aggregate-density parameter retained for compatibility')
    parser.add_argument('--orbit_vis_density_crop_margin', type=float, default=0.015,
                        help='legacy aggregate-density parameter retained for compatibility')

    args = parser.parse_args()

    # Keep run-level reproducibility configurable via CLI seed.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if torch.cuda.is_available() and args.use_gpu:
        args.device = torch.device('cuda:{}'.format(args.gpu))
        print('Using GPU')
    else:
        if hasattr(torch.backends, "mps"):
            args.device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        else:
            args.device = torch.device("cpu")
        print('Using cpu or mps')

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]

    print('Args in experiment:')
    print_args(args)

    Exp = Exp_Long_Term_Forecast

    if args.is_training:
        for ii in range(args.itr):
            # setting record of experiments
            exp = Exp(args)  # set experiments
            setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_dt{}_{}_{}'.format(
                args.task_name,
                args.model_id,
                args.model,
                args.data,
                args.features,
                args.seq_len,
                args.label_len,
                args.pred_len,
                args.d_model,
                args.n_heads,
                args.e_layers,
                args.d_layers,
                args.d_ff,
                args.expand,
                args.d_conv,
                args.factor,
                args.embed,
                args.distil,
                args.des, ii)

            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            exp.train(setting)

            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.test(setting)
            if args.gpu_type == 'mps':
                torch.backends.mps.empty_cache()
            elif args.gpu_type == 'cuda':
                torch.cuda.empty_cache()
    else:
        exp = Exp(args)  # set experiments
        ii = 0
        setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_dt{}_{}_{}'.format(
            args.task_name,
            args.model_id,
            args.model,
            args.data,
            args.features,
            args.seq_len,
            args.label_len,
            args.pred_len,
            args.d_model,
            args.n_heads,
            args.e_layers,
            args.d_layers,
            args.d_ff,
            args.expand,
            args.d_conv,
            args.factor,
            args.embed,
            args.distil,
            args.des, ii)

        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting, test=1)
        if args.gpu_type == 'mps':
            torch.backends.mps.empty_cache()
        elif args.gpu_type == 'cuda':
            torch.cuda.empty_cache()
