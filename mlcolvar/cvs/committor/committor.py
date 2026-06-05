import torch
from mlcolvar.cvs import BaseCV
from mlcolvar.core import FeedForward, Normalization
from mlcolvar.core.loss import CommittorLoss
from mlcolvar.core.nn.utils import Custom_Sigmoid

__all__ = ["Committor"]


class Committor(BaseCV, torch.nn.Module):
    """Base class for data-driven learning of committor function.
    The committor function q is expressed as the output of a neural network optimized with a self-consistent
    approach based on the Kolmogorov's variational principle for the committor and on the imposition of its boundary conditions (see Refs. [1,2]).
    It is also possible to use an approximated variational approach without explicit dependence on the atomic coordinates (see Ref. [3]).
 

    **Data**: for training it requires a DictDataset with the keys 'data', 'labels' and 'weights'

    **Loss**: Minimize Kolmogorov's variational functional of q and impose boundary condition on the metastable states (CommittorLoss) from Refs. [1,2].
              It is also possible to use an approximated variational approach without explicit dependence on the atomic coordinates
    
    References
    ----------
    .. [1] P. Kang, E. Trizio, and M. Parrinello, "Computing the committor using the committor to study the transition state ensemble", Nat. Comput. Sci., 2024, DOI: 10.1038/s43588-024-00645-0
    .. [2] E. Trizio, P. Kang, and M. Parrinello, "Everything everywhere all at once: a probability-based enhanced sampling approach to rare events", Nat. Comput. Sci., 2025, DOI: 10.1038/s43588-025-00799-5
    .. [3] E. Trizio, G. Rossi, and M. Parrinello, "Ceci n'est pas un committor: Efficient sampling via approximated committor functions", J Chem. Phys., 2026, DOI: 10.1063/5.0331622

    See also
    --------
    mlcolvar.cvs.committor.utils.compute_committor_weights
        Utils to compute the appropriate weights for the training set
    mlcolvar.cvs.committor.utils.initialize_committor_masses
        Utils to initialize the masses tensor for the training
    mlcolvar.core.loss.CommittorLoss
        Kolmogorov's variational optimization of committor and imposition of boundary conditions
    mlcolvar.core.loss.utils.SmartDerivatives
        Class to optimize the gradients calculation imporving speed and memory efficiency.
    """

    BLOCKS = ["norm_in", "nn", "sigmoid"]

    def __init__(
        self, 
        layers: list,
        alpha: float,
        atomic_masses: torch.Tensor = None,
        gamma: float = 10000,
        delta_f: float = 0,
        cell: float = None,
        separate_boundary_dataset: bool = True,
        descriptors_derivatives: torch.nn.Module = None,
        log_var: bool = False,
        use_gradients_wrt_positions: bool = True,
        z_regularization: float = 0.0,
        z_threshold: float = None,
        n_dim: int = None,
        norm_in: bool = False,
        options: dict = None,
        **kwargs,
    ):
        """Define a NN-based committor model

        Parameters
        ----------
        layers : list
            Number of neurons per layer
        alpha : float
            Hyperparamer that scales the boundary conditions contribution to loss, i.e. alpha*(loss_bound_A + loss_bound_B)
        atomic_masses : torch.Tensor
            List of masses of all the atoms we are using, for each atom we need to repeat three times for x,y,z, by default None.
            The mlcolvar.cvs.committor.utils.initialize_committor_masses can be used to simplify this.
            If the position-less loss is used, this must be set to None.
        gamma : float, optional
            Hyperparamer that scales the whole loss to avoid too small numbers, i.e. gamma*(loss_var + loss_bound), by default 10000
        delta_f : float, optional
            Delta free energy between A (label 0) and B (label 1), units is kBT, by default 0. 
            State B is supposed to be higher in energy.
        cell : float, optional
            CUBIC cell size length, used to scale the positions from reduce coordinates to real coordinates, by default None
        separate_boundary_dataset : bool, optional
            Switch to exculde boundary condition labeled data from the variational loss, by default True
        descriptors_derivatives : torch.nn.Module, optional
            `SmartDerivatives` object to save memory and time when using descriptors.
            See also mlcolvar.core.loss.committor_loss.SmartDerivatives
        log_var : bool, optional
            Switch to minimize the log of the variational functional, by default False.
        use_gradients_wrt_positions : bool, optional
            Whether to use gradients with respect to positions as prescribed in the original Kolmogorov variational functional, by default True.
            Set to false to use the approximated variational principle defined in Ref. [3] without explicit dependence on the atomic coordinates derivatives.
        z_regularization : float, optional
            Scales a regularization on the learned z space preventing it from exceeding the threshold given with 'z_threshold'.
            The magnitude of the regularization is scaled by the given number, by default 0.0
        z_threshold : float, optional
            Sets a maximum threshold for the z value during the training, by default None. 
            The magnitude of the regularization term is scaled via the `z_regularization` key.
        n_dim : int
            Number of dimensions, by default None. 
            If None, it defaults to 3 for the position-based loss and to 1 for the position-less loss.
        norm_in : bool
            Whether to normalize the input of the NN model, by default False.
        options : dict[str, Any], optional
            Options for the building blocks of the model, by default {}.
            Available blocks: ['nn'] .
        """
        super().__init__(in_features=layers[0], out_features=layers[-1], **kwargs) 
        
        if use_gradients_wrt_positions and atomic_masses is None:
            raise ValueError("atomic_masses must be provided when using Kolmogorov variational functional (use_gradients_wrt_positions is True)")
        elif not use_gradients_wrt_positions:
            if atomic_masses is not None:
                raise ValueError("atomic_masses must be None when using approximated variational principle (use_gradients_wrt_positions is False)")
            if descriptors_derivatives is not None:
                raise ValueError("descriptors_derivatives must be None when using approximated variational principle (use_gradients_wrt_positions is False)")
            
        # =======  LOSS  =======
        self.loss_fn = CommittorLoss(alpha=alpha,
                                     atomic_masses=atomic_masses,
                                     gamma=gamma,
                                     delta_f=delta_f,
                                     cell=cell,
                                     separate_boundary_dataset=separate_boundary_dataset,
                                     descriptors_derivatives=descriptors_derivatives,
                                     log_var=log_var,
                                     use_gradients_wrt_positions=use_gradients_wrt_positions,
                                     z_regularization=z_regularization,
                                     z_threshold=z_threshold,
                                     n_dim=n_dim
        )

        # ======= OPTIONS =======
        # parse and sanitize
        options = self.parse_options(options)

        # ======= BLOCKS =======
        # Initialize norm_in
        o = "norm_in"
        if norm_in and (options[o] is not False) and (options[o] is not None):
            self.norm_in = Normalization(self.in_features, **options[o])

        # initialize NN turning
        o = "nn"
        # set default activation to tanh
        if "activation" not in options[o]: 
            options[o]["activation"] = "tanh"
        self.nn = FeedForward(layers, **options[o])

        # separately add sigmoid activation on last layer, this way it can be deactived
        o = "sigmoid"
        if (options[o] is not False) and (options[o] is not None):
            self.sigmoid = Custom_Sigmoid(**options[o])

    def forward_nn(self, x):
        if self.preprocessing is not None:
            x = self.preprocessing(x)
        if self.norm_in is not None:
            x = self.norm_in(x)
        z = self.nn(x)
        return z

    def training_step(self, train_batch, batch_idx):
        torch.set_grad_enabled(True)

        """Compute and return the training loss and record metrics."""
        # =================get data===================
        x = train_batch["data"]
        # check data are have shape (n_data, -1)
        x = x.reshape((x.shape[0], -1))
        x.requires_grad = True

        labels = train_batch["labels"]
        weights = train_batch["weights"]
        try:
            ref_idx = train_batch["ref_idx"]
        except KeyError:
            ref_idx = None

        # =================forward====================
        z = self.forward_nn(x)
        
        if self.sigmoid is not None:
            q = self.sigmoid(z)
        else:
            q = z        
        
        # ===================loss=====================
        if self.training:
            loss, loss_var, loss_bound_A, loss_bound_B = self.loss_fn(
                x, z, q, labels, weights, ref_idx 
            )
        else:
            loss, loss_var, loss_bound_A, loss_bound_B = self.loss_fn(
                x, z, q, labels, weights, ref_idx 
            )

        # ====================log=====================+
        name = "train" if self.training else "valid"
        self.log(f"{name}_loss", loss, on_epoch=True)
        self.log(f"{name}_loss_var", loss_var, on_epoch=True)
        self.log(f"{name}_loss_bound_A", loss_bound_A, on_epoch=True)
        self.log(f"{name}_loss_bound_B", loss_bound_B, on_epoch=True)
        return loss


def test_committor():
    from mlcolvar.data import DictDataset, DictModule
    from mlcolvar.cvs.committor.utils import initialize_committor_masses, KolmogorovBias
    from mlcolvar.utils.trainer import Trainer
    
    torch.manual_seed(42)
    # create two fake atoms and use their fake positions
    atomic_masses = initialize_committor_masses(atom_types=[0,1], masses=[15.999, 1.008])
    # create dataset
    samples = 20
    X = torch.randn((4*samples, 6))
    
    # create labels
    y = torch.zeros(X.shape[0])
    y[samples:] += 1
    y[int(2*samples):] += 1
    y[int(3*samples):] += 1
    
    # create weights
    w = torch.ones(X.shape[0])

    dataset = DictDataset({"data": X, "labels": y, "weights": w})
    datamodule = DictModule(dataset, lengths=[1])
    
    # train model
    
    # dataset separation
    torch.manual_seed(42)
    ref_out = torch.Tensor([[0.6459],[0.6351],[0.6267],[0.5476],[0.5922],[0.5331],[0.5888],[0.5618],[0.5770],[0.5807],
                            [0.5430],[0.5903],[0.6111],[0.5858],[0.6332],[0.5629],[0.5594],[0.6269],[0.5591],[0.5762],
                            [0.6072],[0.6193],[0.5819],[0.5282],[0.5850],[0.5510],[0.5527],[0.6482],[0.5269],[0.5605],
                            [0.6382],[0.5800],[0.6467],[0.5865],[0.6018],[0.6551],[0.5547],[0.5957],[0.6038],[0.5853],
                            [0.5664],[0.5966],[0.5835],[0.5843],[0.6057],[0.5427],[0.6276],[0.5944],[0.6431],[0.6273],
                            [0.6350],[0.6121],[0.6490],[0.6876],[0.5952],[0.5934],[0.6445],[0.5719],[0.6126],[0.5905],
                            [0.5828],[0.5465],[0.6077],[0.5667],[0.6521],[0.5645],[0.6251],[0.6204],[0.6627],[0.5786],
                            [0.6212],[0.6052],[0.5674],[0.6318],[0.5553],[0.5610],[0.6377],[0.5799],[0.5482],[0.6643]])
    ref_bias = torch.Tensor([-7.0043, -7.3869, -7.5122, -7.3415, -6.7731, -6.9427, -7.5620, -7.3373,
                             -7.4497, -7.3103, -7.1937, -7.1411, -7.5511, -7.1323, -7.2260, -7.3741,
                             -7.2289, -7.4011, -7.4475, -7.6671, -7.5863, -7.0874, -7.4753, -6.9649,
                             -7.5549, -7.3990, -6.4780, -7.1248, -7.0490, -7.2743, -6.9889, -7.4742,
                             -7.4146, -6.7384, -7.3857, -6.6919, -7.1315, -6.5481, -7.3444, -7.3376,
                             -7.4239, -7.7344, -7.5848, -6.9839, -7.5242, -6.6782, -7.3860, -7.0786,
                             -7.4857, -7.3712, -7.2274, -7.3951, -7.2451, -6.0905, -7.6572, -7.3610,
                             -7.1394, -7.5564, -7.7142, -7.3997, -7.0172, -7.4321, -7.3585, -7.4534,
                             -7.0793, -7.0623, -7.3908, -7.4570, -7.1462, -7.6213, -7.4564, -7.6780,
                             -7.4348, -7.2876, -7.5513, -7.1224, -7.2630, -7.6002, -7.2576, -6.6744])
    trainer = Trainer(max_epochs=5, logger=None, enable_checkpointing=False, limit_val_batches=0, num_sanity_val_steps=0)
    model = Committor(layers=[6, 4, 2, 1], atomic_masses=atomic_masses, alpha=1e-1)
    trainer.fit(model, datamodule)
    out = model(X)
    out.sum().backward()
    assert( torch.allclose(out, ref_out, atol=1e-3) )
    bias_model = KolmogorovBias(input_model=model, beta=1, epsilon=1e-6, lambd=1)
    bias = bias_model(X)
    assert( torch.allclose(bias, ref_bias, atol=1e-3) )


    # naive whole dataset
    torch.manual_seed(42)
    ref_out = torch.Tensor([[0.6459],[0.6351],[0.6267],[0.5476],[0.5922],[0.5331],[0.5888],[0.5618],[0.5770],[0.5807],
                            [0.5430],[0.5903],[0.6111],[0.5858],[0.6332],[0.5629],[0.5594],[0.6269],[0.5591],[0.5762],
                            [0.6072],[0.6193],[0.5819],[0.5282],[0.5850],[0.5510],[0.5527],[0.6482],[0.5269],[0.5605],
                            [0.6382],[0.5801],[0.6467],[0.5865],[0.6018],[0.6551],[0.5547],[0.5957],[0.6038],[0.5853],
                            [0.5664],[0.5966],[0.5835],[0.5843],[0.6057],[0.5427],[0.6276],[0.5944],[0.6430],[0.6273],
                            [0.6350],[0.6121],[0.6490],[0.6876],[0.5952],[0.5934],[0.6445],[0.5719],[0.6126],[0.5905],
                            [0.5828],[0.5465],[0.6077],[0.5667],[0.6521],[0.5645],[0.6251],[0.6204],[0.6627],[0.5786],
                            [0.6212],[0.6052],[0.5674],[0.6318],[0.5553],[0.5610],[0.6377],[0.5799],[0.5482],[0.6643]])
    trainer = Trainer(max_epochs=5, logger=None, enable_checkpointing=False, limit_val_batches=0, num_sanity_val_steps=0)
    model = Committor(layers=[6, 4, 2, 1], atomic_masses=atomic_masses, alpha=1e-1, separate_boundary_dataset=False)
    trainer.fit(model, datamodule)
    out = model(X)
    out.sum().backward()
    assert( torch.allclose(out, ref_out, atol=1e-3) )

    # test log loss
    torch.manual_seed(42)
    ref_out = torch.Tensor([[0.6459],[0.6351],[0.6267],[0.5476],[0.5922],[0.5331],[0.5888],[0.5618],[0.5770],[0.5807],
                            [0.5430],[0.5903],[0.6111],[0.5858],[0.6332],[0.5629],[0.5594],[0.6269],[0.5591],[0.5762],
                            [0.6072],[0.6193],[0.5819],[0.5282],[0.5850],[0.5510],[0.5527],[0.6482],[0.5269],[0.5605],
                            [0.6382],[0.5800],[0.6467],[0.5865],[0.6018],[0.6551],[0.5547],[0.5957],[0.6038],[0.5853],
                            [0.5664],[0.5966],[0.5835],[0.5843],[0.6057],[0.5427],[0.6276],[0.5944],[0.6431],[0.6273],
                            [0.6350],[0.6121],[0.6490],[0.6876],[0.5952],[0.5934],[0.6445],[0.5719],[0.6126],[0.5905],
                            [0.5828],[0.5465],[0.6077],[0.5667],[0.6521],[0.5645],[0.6251],[0.6204],[0.6627],[0.5786],
                            [0.6212],[0.6052],[0.5674],[0.6318],[0.5553],[0.5610],[0.6377],[0.5799],[0.5482],[0.6643]])
    trainer = Trainer(max_epochs=5, logger=None, enable_checkpointing=False, limit_val_batches=0, num_sanity_val_steps=0)
    model = Committor(layers=[6, 4, 2, 1], atomic_masses=atomic_masses, alpha=1e-1, log_var=True)
    trainer.fit(model, datamodule)
    out = model(X)
    out.sum().backward()
    assert( torch.allclose(out, ref_out, atol=1e-3) )

    # test z regularization
    torch.manual_seed(42)
    ref_out = torch.Tensor([[0.6461],[0.6348],[0.6267],[0.5476],[0.5921],[0.5331],[0.5886],[0.5615],[0.5769],[0.5805],
                            [0.5430],[0.5902],[0.6111],[0.5857],[0.6333],[0.5630],[0.5596],[0.6268],[0.5590],[0.5763],
                            [0.6072],[0.6192],[0.5821],[0.5281],[0.5851],[0.5509],[0.5524],[0.6482],[0.5270],[0.5605],
                            [0.6380],[0.5803],[0.6466],[0.5864],[0.6018],[0.6550],[0.5545],[0.5956],[0.6037],[0.5853],
                            [0.5662],[0.5968],[0.5835],[0.5841],[0.6059],[0.5424],[0.6278],[0.5944],[0.6429],[0.6275],
                            [0.6351],[0.6119],[0.6489],[0.6876],[0.5952],[0.5933],[0.6446],[0.5718],[0.6125],[0.5904],
                            [0.5826],[0.5468],[0.6076],[0.5665],[0.6521],[0.5645],[0.6249],[0.6205],[0.6625],[0.5788],
                            [0.6213],[0.6053],[0.5674],[0.6319],[0.5553],[0.5610],[0.6376],[0.5801],[0.5481],[0.6645]])
    trainer = Trainer(max_epochs=5, logger=None, enable_checkpointing=False, limit_val_batches=0, num_sanity_val_steps=0)
    model = Committor(layers=[6, 4, 2, 1], atomic_masses=atomic_masses, alpha=1e-1, z_regularization=100, z_threshold=0.000001)
    trainer.fit(model, datamodule)
    out = model(X)
    out.sum().backward()
    assert( torch.allclose(out, ref_out, atol=1e-3) )

    # test position-less loss
    torch.manual_seed(42)
    ref_out = torch.Tensor([[0.6495],[0.6352],[0.6273],[0.5461],[0.5924],[0.5311],[0.5871],[0.5602],[0.5753],[0.5786],
                            [0.5427],[0.5892],[0.6124],[0.5849],[0.6356],[0.5627],[0.5604],[0.6267],[0.5584],[0.5763],
                            [0.6079],[0.6203],[0.5838],[0.5267],[0.5868],[0.5493],[0.5499],[0.6497],[0.5265],[0.5605],
                            [0.6375],[0.5814],[0.6463],[0.5866],[0.6034],[0.6563],[0.5537],[0.5961],[0.6042],[0.5851],
                            [0.5651],[0.5985],[0.5830],[0.5819],[0.6076],[0.5400],[0.6289],[0.5949],[0.6425],[0.6295],
                            [0.6371],[0.6121],[0.6484],[0.6895],[0.5951],[0.5929],[0.6465],[0.5709],[0.6113],[0.5884],
                            [0.5824],[0.5469],[0.6084],[0.5658],[0.6539],[0.5640],[0.6253],[0.6217],[0.6629],[0.5793],
                            [0.6219],[0.6057],[0.5676],[0.6345],[0.5551],[0.5600],[0.6382],[0.5816],[0.5467],[0.6677]])
    trainer = Trainer(max_epochs=5, logger=None, enable_checkpointing=False, limit_val_batches=0, num_sanity_val_steps=0)
    model = Committor(layers=[6, 4, 2, 1], atomic_masses=None, alpha=1e-1, use_gradients_wrt_positions=False)
    trainer.fit(model, datamodule)
    out = model(X)
    print(out)
    out.sum().backward()
    assert( torch.allclose(out, ref_out, atol=1e-3) )

    # test z_regularization errors
    trainer = Trainer(max_epochs=5, logger=None, enable_checkpointing=False, limit_val_batches=0, num_sanity_val_steps=0)
    for z_regularization, z_threshold in zip([10,   0,      -1,     10], 
                                             [None, 10,      1,     -1]):
        try:
            model = Committor(layers=[6, 4, 2, 1], atomic_masses=atomic_masses, alpha=1e-1, z_regularization=z_regularization, z_threshold=z_threshold, n_dim=2)
            trainer.fit(model, datamodule)
        except ValueError as e:
            print("[TEST LOG] Checked this error: ", e)

    # test dimension error
    try:
        trainer = Trainer(max_epochs=5, logger=None, enable_checkpointing=False, limit_val_batches=0, num_sanity_val_steps=0)
        model = Committor(layers=[6, 4, 2, 1], atomic_masses=atomic_masses, alpha=1e-1, z_regularization=10, z_threshold=1, n_dim=2)
        trainer.fit(model, datamodule)
    except RuntimeError as e:
        print("[TEST LOG] Checked this error: ", e)




def test_committor_with_derivatives():
    from mlcolvar.cvs.committor.utils import initialize_committor_masses
    from mlcolvar.data import DictModule, DictDataset
    from mlcolvar.core.loss.utils.smart_derivatives import SmartDerivatives, compute_descriptors_derivatives
    from mlcolvar.core.transform import PairwiseDistances
    from mlcolvar.utils.trainer import Trainer
    
    torch.manual_seed(42)
    n_atoms = 10
    kT = 2.49432
    
    # input positions for alanine example 
    ref_pos = torch.Tensor([[ 1.2980, 0.5370, 1.3370, 1.3270, 0.5710, 1.1960, 1.4110, 0.5070, 1.1310, 1.2520, 0.6710, 1.1440,
                              1.2490, 0.6890, 0.9990, 1.1270, 0.6130, 0.9550, 1.2340, 0.8420, 0.9810, 1.1860, 0.9140, 1.0700,
                              1.2790, 0.8870, 0.8630, 1.2550, 1.0230, 0.8240 ],
                            [ 2.7530, 0.7150, 0.5170, 2.8460, 0.6150, 0.5780, 2.9520, 0.6560, 0.6220, 2.8150, 0.4870, 0.5730,
                              2.9100, 0.3830, 0.6150, 2.9310, 0.3890, 0.7690, 2.8520, 0.2450, 0.5830, 2.7300, 0.2380, 0.5550,
                              2.9420, 0.1390, 0.5840, 2.9030, -0.0030, 0.5690 ],
                            [ 0.4830, 2.5610, 2.9980, 0.5620, 2.5410, 2.8660, 0.5080, 2.4950, 2.7660, 0.6960, 2.5590, 2.8790,
                              0.8060, 2.5410, 2.7750, 0.7890, 2.6570, 2.6680, 0.9450, 2.5390, 2.8400, 0.9620, 2.5380, 2.9610,
                              1.0510, 2.5430, 2.7590, 1.1860, 2.5410, 2.7990 ],
                            [ 1.0680, 0.1770, 0.1670, 0.9560, 0.2290, 0.0920, 0.9320, 0.1730, -0.0070, 0.8770, 0.3280, 0.1460,
                              0.7710, 0.4040, 0.0760, 0.7230, 0.5180, 0.1660, 0.8270, 0.4640, -0.0530, 0.9010, 0.5650, -0.0450,
                              0.7790, 0.4160, -0.1670, 0.8260, 0.4500, -0.2950 ],
                            [ 2.4600, 0.5670, 2.4940, 2.6050, 0.5640, 2.5060, 2.6660, 0.4630, 2.5020, 2.6640, 0.6830, 2.5220,
                              2.8040, 0.7250, 2.5200, 2.8880, 0.6370, 2.6190, 2.8690, 0.7270, 2.3820, 2.9600, 0.8080, 2.3570,
                              2.8260, 0.6310, 2.3010, 2.8630, 0.6170, 2.1580 ]]
                          )

    # weights for inputs                     
    ref_weights = torch.Tensor([1.4809, 0.0736, 0.3693, 0.1849, 0.0885])
    
    # initialize dataset with positions
    dataset = DictDataset({"data": ref_pos, "weights": ref_weights, "labels": torch.arange((len(ref_pos)))})

    # initialize descriptors calculations: all pairwise distances
    ComputeDistances = PairwiseDistances(n_atoms=10, 
                                         PBC=False, 
                                         cell=[1, 1, 1], 
                                         scaled_coords=False)

    # create friction tensor
    masses = initialize_committor_masses(atom_types=[0,0,1,2,0,0,0,1,2,0], 
                                         masses=[ 12.011, 12.011, 15.999, 14.0067, 12.011, 12.011, 12.011, 15.999, 14.0067, 12.011])


    # --------------------------------- TRAIN MODELS ---------------------------------
    # Train the models: positions as input, desc as input with smartderivatives and passing derivatives
    for separate_boundary_dataset in [False, True]:
    
        # 1 ------------ Positions as input ------------
        # initialize datamodule
        torch.manual_seed(42)
        datamodule = DictModule(dataset, lengths=[1.0])
    
        # seed for reproducibility
        model = Committor(layers=[45, 20, 1],
                        atomic_masses=masses,
                        alpha=1, 
                        separate_boundary_dataset=separate_boundary_dataset)

        # here we use the preprocessing
        model.preprocessing = ComputeDistances

        trainer = Trainer(
            accelerator='cpu',
            callbacks=None,
            max_epochs=6,
            enable_progress_bar=False,
            enable_checkpointing=False,
            logger=False,
            limit_val_batches=0,
            num_sanity_val_steps=0,
        )

        # fit
        trainer.fit(model, datamodule)

        # save outputs as a reference
        X = dataset["data"]
        
        # this is to check other strategies
        ref_output = model(X)
        if separate_boundary_dataset:
            ref_output_check = torch.Tensor([[0.4759],
                                            [0.4765],
                                            [0.4828],
                                            [0.4786],
                                            [0.4725]])
        else:
            ref_output_check = torch.Tensor([[0.4756],
                                            [0.4762],
                                            [0.4825],
                                            [0.4783],
                                            [0.4723]])
            
        assert( (torch.allclose(ref_output, ref_output_check, atol=1e-3)))

        if not separate_boundary_dataset:
            # 2 ------------ Descriptors as input + explicit pass derivatives ------------
            # get descriptor and their derivatives
            pos, desc, d_desc_d_pos = compute_descriptors_derivatives(dataset=dataset,
                                                                    descriptor_function=ComputeDistances,
                                                                    n_atoms=n_atoms,
                                                                    separate_boundary_dataset=separate_boundary_dataset)

            dataset_desc = DictDataset({"data": desc, "weights": ref_weights, "labels": torch.arange((len(ref_pos)))}, create_ref_idx=True)

            # seed for reproducibility
            torch.manual_seed(42)
            datamodule = DictModule(dataset_desc, lengths=[1.0])
            
            model = Committor(layers=[45, 20, 1],
                            atomic_masses=masses,
                            alpha=1, 
                            separate_boundary_dataset=separate_boundary_dataset,
                            descriptors_derivatives=d_desc_d_pos)
            
            trainer = Trainer(
                accelerator='cpu',
                callbacks=None,
                max_epochs=6,
                enable_progress_bar=False,
                enable_checkpointing=False,
                logger=False,
                limit_val_batches=0,
                num_sanity_val_steps=0,
            )

            # fit
            trainer.fit(model, datamodule)

            # save outputs as a reference
            X = dataset_desc["data"]
            
            # this is to check other strategies
            ref_output = model(X)
            assert( (torch.allclose(ref_output, ref_output_check, atol=1e-3)))

            # test errors
            try:
                # separate boundary with explicit derivatives
                model = Committor(layers=[45, 20, 1],
                            atomic_masses=masses,
                            alpha=1, 
                            separate_boundary_dataset=True,
                            descriptors_derivatives=d_desc_d_pos)
                trainer = Trainer(
                    accelerator='cpu',
                    callbacks=None,
                    max_epochs=6,
                    enable_progress_bar=False,
                    enable_checkpointing=False,
                    logger=False,
                    limit_val_batches=0,
                    num_sanity_val_steps=0,
                )
                trainer.fit(model, datamodule)
            except ValueError as e:
                print("[TEST LOG] Checked this error: ", e)


        # 3 ------------ Descriptors as input + SmartDerivatives ------------
        # initialize smart derivatives, we do it explicitly to test different functionalities
        smart_derivatives = SmartDerivatives()
        smart_dataset = smart_derivatives.setup(dataset=dataset,
                                                descriptor_function=ComputeDistances,
                                                n_atoms=n_atoms,
                                                separate_boundary_dataset=separate_boundary_dataset)
        
        # seed for reproducibility
        torch.manual_seed(42)
        datamodule = DictModule(smart_dataset, lengths=[1.0])

        model = Committor(layers=[45, 20, 1],
                        atomic_masses=masses,
                        alpha=1, 
                        separate_boundary_dataset=separate_boundary_dataset,
                        descriptors_derivatives=smart_derivatives)
        
        trainer = Trainer(
            accelerator='cpu',
            callbacks=None,
            max_epochs=6,
            enable_progress_bar=False,
            enable_checkpointing=False,
            logger=False,
            limit_val_batches=0,
            num_sanity_val_steps=0,
        )

        # fit
        trainer.fit(model, datamodule)

        # save outputs as a reference
        X = smart_dataset["data"]
        
        # this is to check other strategies
        ref_output = model(X)
        assert( (torch.allclose(ref_output, ref_output_check, atol=1e-3)))

        # test errors
        try:
            # no ref_idx!
            wrong_dataset = DictDataset(data=smart_dataset['data'], labels=smart_dataset['labels'], weights=smart_dataset['weights'])
            wrong_datamodule = DictModule(wrong_dataset, lengths=[1.0])
            trainer = Trainer(
                accelerator='cpu',
                callbacks=None,
                max_epochs=6,
                enable_progress_bar=False,
                enable_checkpointing=False,
                logger=False,
                limit_val_batches=0,
                num_sanity_val_steps=0,
            )
            trainer.fit(model, wrong_datamodule)
        except ValueError as e:
            print("[TEST LOG] Checked this error: ", e)
    
