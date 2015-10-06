## Probability Distributions

pomegranate has natively implemented many distributions and kernel densities, and allows you to define your own distributions on the fly (though this is not as simple as it has been in the past).

The current list of distributions, and their parameters, are as follows:

**Univariate Distributions**
```
* UniformDistribution( low, high, frozen=False )
* NormalDistribution( mean, std, frozen=False )
* LogNormalDistribution( mean, std, frozen=False )
* DiscreteDistribution( character_dictionary, frozen=False )
* BetaDistribution( alpha, beta, frozen=False )
* ExponentialDistribution( rate, frozen=False )
* GammaDistribution( rate, frozen=False )
* ExtremeValueDistribution( mu, sigma, epsilon, frozen=True )
* LambdaDistribution( function, frozen=True )
* GaussianKernelDensity( points, bandwidth=1, weights=None, frozen=False )
* UniformKernelDensity( points, bandwidth=1, weights=None, frozen=False )
* TriangleKernelDensity( points, bandwidth=1, weights=None, frozen=False )
* MixtureDistribution( distributions, weights=None, frozen=True )
```
**Multivariate Distributions**
```
* IndependentComponentsDistribution( distributions, frozen=False )
* MultivariateGaussianDistribution( means, covariance, frozen=False )
* JointProbabilityTable( table, neighbors, keys=None, frozen=False )
* ConditionalProbabilityTable( table, parents, keys=None, frozen=False )
```

Each of these distributions have the following methods:
```
* log_probability( symbol ): Calculate the log probability of an emission under this distribution
* sample(): Return an emission randomly generated from this distribution
* from_sample( items, weights=None, inertia=0.0 ): Train the distribution without inertia, meaning that it will train on the new samples and throw away the old parameters completely.
* train( items, weights=None, inertia=0.0 ): Alternate wrapper for "from_sample"
* summarize( items, weights ): Summarize some data into sufficient statistics, but don't update using them yet
* from_summaries( inertia=0.0 ): Update parameters using the summary statistics.
* __str__: Return a human readable version of the distribution, which can rebuild itself if executed.
* freeze(): Freezes the distribution, making it so its parameters do not update during training
* thaw(): Thaws a frozen distribution, making it so parameters will update during training again.
* plot( n=1000, **kwargs ): Plot a random sample of n points from the sample. Takes in matplotlib style parameters 
```