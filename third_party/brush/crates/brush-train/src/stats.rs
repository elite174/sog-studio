use burn::{
    prelude::Int,
    tensor::{Device, Tensor},
};
use tracing::trace_span;

pub(crate) struct RefineRecord {
    // Helper tensors for accumulating peak viewspace_xy gradients and observation
    // counts per gaussian. Used in pruning and densification.
    pub refine_weight_norm: Tensor<1>,
    pub vis_weight: Tensor<1>,
    pub max_screen_size: Tensor<1>,
    pub steps_collected: u32,
}

impl RefineRecord {
    pub(crate) fn new(num_points: u32, device: &Device) -> Self {
        Self {
            refine_weight_norm: Tensor::<1>::zeros([num_points as usize], device),
            vis_weight: Tensor::<1>::zeros([num_points as usize], device),
            max_screen_size: Tensor::<1>::zeros([num_points as usize], device),
            steps_collected: 0,
        }
    }

    pub(crate) fn gather_stats(
        &mut self,
        refine_weight: Tensor<1>,
        visible: Tensor<1>,
        screen_radius: Tensor<1>,
    ) {
        let _span = trace_span!("Gather stats").entered();
        self.refine_weight_norm = refine_weight.max_pair(self.refine_weight_norm.clone());
        self.vis_weight = self.vis_weight.clone() + visible;
        self.max_screen_size = screen_radius.max_pair(self.max_screen_size.clone());
        self.steps_collected = self.steps_collected.saturating_add(1);
    }

    pub(crate) fn keep(self, indices: Tensor<1, Int>) -> Self {
        Self {
            refine_weight_norm: self.refine_weight_norm.select(0, indices.clone()),
            vis_weight: self.vis_weight.clone().select(0, indices.clone()),
            max_screen_size: self.max_screen_size.select(0, indices),
            steps_collected: self.steps_collected,
        }
    }
}
