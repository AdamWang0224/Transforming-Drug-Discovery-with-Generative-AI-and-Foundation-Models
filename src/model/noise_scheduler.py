import math
import torch
import torch.nn as nn
import numpy as np
from typing import List, Optional, Tuple, Union
from einops import rearrange

class Noise_Scheduler(nn.Module):
    def __init__(self, 
                 num_timesteps: int,
                 p: float = 0.3, 
                 kappa: float = 2.0,
                 eta_T: float = 0.999,
                 device="cpu",
    ):
        super().__init__()
        self.T = num_timesteps # Total number of training timesteps
        self.p = p  # Power for beta calculation
        self.kappa = kappa  # Kappa value for noise scaling
        
        # 1) Calculate η_1, η_T
        eta_1 = min(1e-3, (0.04 / kappa) ** 2)
        eta_1 = torch.tensor(eta_1, dtype=torch.float32, device=device)

        eta_T = torch.tensor(eta_T, dtype=torch.float32, device=device)
        
        # 2) Calculate β_t = ((t-1)/(T-1))^p * (T-1)，t=1...T
        t = torch.arange(1, self.T+1, dtype=torch.float32, device=device)
        beta = ((t-1) / (self.T-1))**p * (self.T-1)

        # 3) b0 = exp(1/ 2(T-1) * log(η_T / η_1)) (η_T / η_1)^(1/2(T-1))
        b0 = (eta_T / eta_1) ** (0.5 / (self.T-1))
        
        # 4) Calculate \sqrt η_t = η_1 * b0^(t-1)
        sqrt_eta = torch.sqrt(eta_1) * b0**beta
        eta = sqrt_eta**2  # η_t = \sqrt η_t^2
        
        # 5) Calculate α_t = η_t - η_{t-1}
        alpha = torch.zeros(self.T, dtype=torch.float32, device=device)
        alpha[0] = eta_1
        alpha[1:] = eta[1:] - eta[:-1]

        # self.eta = eta
        # self.sqrt_eta = sqrt_eta
        # self.alphas = alpha
 
        # 6) register_buffer
        self.register_buffer("eta", eta)
        self.register_buffer("alphas", alpha)
        self.register_buffer("sqrt_eta", sqrt_eta)

    def add_noise(self, 
                x0: torch.Tensor,
                residual: torch.Tensor,
                time_steps: torch.Tensor,
                noise: Optional[torch.Tensor] = None,
                kappa: float = 2.0,
                ):
        eta_t = self.get_eta_t(time_steps) # [B]
        sqrt_eta_t = self.get_sqrt_eta_t(time_steps) # [B]

        eta_t = rearrange(eta_t, 'b -> b 1 1 1')
        sqrt_eta_t = rearrange(sqrt_eta_t, 'b -> b 1 1 1')

        # Generate noise
        if noise is None:
            noise = torch.randn_like(x0)

        # Calculate noisy image
        noisy_image = x0 + eta_t * residual + kappa * sqrt_eta_t * noise
        return noisy_image

    def get_alpha_t(self, t):
        return self.alphas[t]

    def get_eta_t(self, t):
        return self.eta[t]

    def get_sqrt_eta_t(self, t):
        return self.sqrt_eta[t]

    def get_kappa(self):
        return self.kappa
    
    def set_inference_timesteps(self, num_inference_steps: int=50):
        """
        Set the number of inference steps for the DDPM sampler.
            999, 998, 997, 996, ... 2, 1, 0 
        we space this time scheduler:
            999, 999-20, 999-40, ..., 0
        """
        if num_inference_steps <= 0:
            raise ValueError("Number of inference steps must be positive.")
        
        self.num_inference_steps = num_inference_steps
        step_ratio = self.T // num_inference_steps
        self.inference_timesteps = (
            np.arange(0, num_inference_steps, dtype=np.float32) * step_ratio
        ).round()[::-1].copy().astype(np.int64)

        self.inference_timesteps = torch.from_numpy(self.inference_timesteps)

    def set_strength(self, strength: float=1.0):
        """
        Set the strength of the noise schedule for inference.
        This method modifies the inference timesteps based on the strength parameter.
        Args:
            strength (float): A value between 0 and 1 indicating the strength of the noise.
            
            If strength is 1.0, the full noise schedule is used.
            If strength is 0.0, no noise is added.
        """
        # assert that set_inference_timesteps has been called
        if not hasattr(self, 'num_inference_steps'):
            raise ValueError("set_inference_timesteps must be called before set_strength.")
        
        start_step = self.num_inference_steps - int(self.num_inference_steps * strength)
        self.inference_timesteps = self.inference_timesteps[start_step:]
        self.start_step = start_step

    def get_mse_weights(self,
                        time_steps: torch.Tensor) -> float:
        """
        Get the MSE weights for the given time steps (eq (8) in ResShift paper).
        Args:
            time_steps (torch.Tensor): The time steps for which to get the MSE weights.
        Returns:
            float: The MSE weights for the given time steps.
        """
        if time_steps.dim() != 1:
            raise ValueError("time_steps must be a 1D tensor.")
        
        # Equation is w_t = alpha_t \ (2 * kappa^2 * eta_t * eta_{t-1})
        prev_t = time_steps - 1
        if torch.any(prev_t < 0):
            # for eta_{t-1} we use eta_1 as the previous value for the first time step
            prev_t = torch.clamp(prev_t, min=0)
        w_t = self.get_alpha_t(time_steps) / (2 * (self.kappa ** 2) * self.get_eta_t(time_steps) * self.get_eta_t(prev_t))
        w_t = w_t.to(dtype=torch.float32)
        return w_t
        
    def _get_previous_timestep(self, time_step: int) -> int:
        """
        Get the previous time step during inference based on the current time step.
        Args:
            time_step (int): The current time step.
        Returns:
            int: The previous time step.
        """
        # previous_time_step = current_time_step - inference_timestep_interval
        prev_t = time_step - (self.T // self.num_inference_steps)

        return prev_t

    def _get_variance(self, time_step: int) -> torch.Tensor:
        """
        Get the variance for the given time step. eq (6) & (7)
        Args:
            time_step (int): The time step for which to get the variance.
        Returns:
            torch.Tensor: The variance for the given time step.
        """
        if time_step < 0 or time_step >= self.T:
            raise ValueError("Time step must be in the range [0, num_training_steps).")
        
        prev_t = self._get_previous_timestep(time_step)

        alpha_t = self.alphas[time_step].to(dtype=torch.float32)
        eta_t = self.eta[time_step].to(dtype=torch.float32)
        eta_prev_t = self.eta[prev_t].to(dtype=torch.float32) if prev_t >= 0 else self.eta[0]

        # Compute the variance using the formula from ResShift paper eq (6)
        variance = (self.kappa ** 2) * (eta_prev_t / eta_t) * alpha_t
        variance = torch.clamp(variance, min=1e-20)  # Avoid division by zero

        return variance

    
    def step(self, 
             time_step: int, 
             latents: torch.Tensor, 
             model_output: torch.Tensor):
        """
        Perform a single step of the noise scheduler.
        Args:
            time_step (int): The current time step.
            latents (torch.Tensor): The current latent representation.
            model_output (torch.Tensor): The output from the model at the current time step.
                we expect the model_output to be the predicted ground truth if image ffor this implementation.
        Returns:
            torch.Tensor: The predicted previous sample at the current time step.
        """
        t = time_step
        prev_t = self._get_previous_timestep(t)

        eta_t = self.get_eta_t(t)
        # eta_prev_t = self.get_eta_t(prev_t) if prev_t >= 0 else self.get_eta_t(0)
        eta_prev_t = self.get_eta_t(prev_t) if prev_t >= 0 else 0.

        alpha_t = self.get_alpha_t(t)

        # Compute the coefficients for the prediction with eq (6)
        coeff_current_sample = eta_prev_t / eta_t
        coeff_model_prediction = alpha_t / eta_t

        # Compute the mean of the next sample
        pred_prev_sample = coeff_current_sample * latents + coeff_model_prediction * model_output

        # print(f"Step {t}: coeff_current_sample={coeff_current_sample}, \
        #       coeff_model_prediction={coeff_model_prediction}, \
        #         variance={self._get_variance(t).item()}")

        # Add noise to the prediction if t > 0
        variance = 0
        if t > 0:
            device = model_output.device
            noise = torch.randn(model_output.shape,
                                device=device, dtype=model_output.dtype)
            variance = self._get_variance(t).to(device, dtype=model_output.dtype) ** 0.5 * noise

        pred_prev_sample = pred_prev_sample + variance

        return pred_prev_sample

    def print_coefficients_and_variance(self):
        """
        Print the coefficients and variance for each time step.
        This is useful for debugging and understanding the noise scheduler.
        """
        self.num_inference_steps = getattr(self, 'num_inference_steps', self.T)  # Fallback to T if not set
        for t in range(self.T):
            coeff_current_sample = self.get_eta_t(t - 1) / self.get_eta_t(t) if t > 0 else 0
            coeff_model_prediction = self.get_alpha_t(t) / self.get_eta_t(t)
            variance = self._get_variance(t)

            print(f"Time step {t}: coeff_current_sample={coeff_current_sample}, "
                  f"coeff_model_prediction={coeff_model_prediction}, "
                  f"variance={variance.item()}")


if __name__ == "__main__":
    # Example usage
    print("Noise Scheduler Test Example")
    num_timesteps = 15
    noise_scheduler = Noise_Scheduler(num_timesteps, p=0.3, kappa=2.0, eta_T=0.999, device="cpu")
    
    # Create a test input tensor
    x0 = torch.randn(10, 3, 64, 64)  # Batch of 10 images, 3 channels, 64x64 pixels
    x0_residual = torch.randn_like(x0)  # Dummy residual tensor

    # randomly select time steps for noise addition
    t = torch.randint(0, num_timesteps, (x0.size(0),))

    print(f"Input shape: {x0.shape}, Residual shape: {x0_residual.shape}, Time steps: {t}")
    
    # Generate noisy images
    noisy_images = noise_scheduler.add_noise(x0, x0_residual, t)
    
    print(f"Generated {len(noisy_images)} noisy images.")
    print(f"Shape of first noisy image: {noisy_images[0].shape}")

    # test get_mse_weights
    time_steps_tensor = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14], dtype=torch.int64)
    mse_weights = noise_scheduler.get_mse_weights(time_steps_tensor)
    print(f"MSE Weights for time steps {time_steps_tensor.tolist()}: {mse_weights.tolist()}")
    sqrt_eta_t = noise_scheduler.get_sqrt_eta_t(time_steps_tensor)
    print(f"Square root of eta_t for time steps {time_steps_tensor.tolist()}: {sqrt_eta_t.tolist()}")

    noise_scheduler.print_coefficients_and_variance()