## Probability Distributions

pomegranate has natively implemented many distributions and kernel densities, and has made it extremely easy for you to define your own on the fly!

The current list of distributions, and their parameters, are as follows:

**Univariate Distributions**
```
UniformDistribution( low, high, frozen=False )
NormalDistribution( mean, std, frozen=False )
LogNormalDistribution( mean, std, frozen=False )
DiscreteDistribution( character_dictionary, frozen=False )
BetaDistribution( alpha, beta, frozen=False )
ExponentialDistribution( rate, frozen=False )
GammaDistribution( rate, frozen=False )
InverseGammaDistribution( rate, frozen=False )
ExtremeValueDistribution( mu, sigma, epsilon, frozen=True )
LambdaDistribution( function, frozen=True )
GaussianKernelDensity( points, bandwidth=1, weights=None, frozen=False )
UniformKernelDensity( points, bandwidth=1, weights=None, frozen=False )
TriangleKernelDensity( points, bandwidth=1, weights=None, frozen=False )
MixtureDistribution( distributions, weights=None, frozen=True )
```
**Multivariate Distributions**
```
IndependentComponentsDistribution( distributions, frozen=False )
MultivariateGaussianDistribution( means, covariance, frozen=False )
JointProbabilityTable( table, neighbors, keys=None, frozen=False )
ConditionalProbabilityTable( table, parents, keys=None, frozen=False )
```

Each of these distributions have the following methods:

* log_probability( symbol ): Calculate the log probability of an emission under this distribution
* sample(): Return an emission randomly generated from this distribution
* from_sample( items, weights=None, inertia=0.0 ): Train the distribution without inertia, meaning that it will train on the new samples and throw away the old parameters completely.
* train( items, weights=None, inertia=0.0 ): Alternate wrapper for "from_sample"
* summarize( items, weights ): Summarize some data into sufficient statistics, but don't update using them yet
* from_summaries( inertia=0.0 ): Update parameters using the summary statistics.
* \_\_str\_\_: Return a human readable version of the distribution, which can rebuild itself if executed.
* freeze(): Freezes the distribution, making it so its parameters do not update during training
* thaw(): Thaws a frozen distribution, making it so parameters will update during training again.
* plot( n=1000, **kwargs ): Plot a random sample of n points from the sample. Takes in matplotlib style parameters 

Building your own distributions is simple! All distributions inherit from the abstract Distribution class, and must have a log_probability method to work. It must also include a sample and from_sample method if you wish to generate samples from your model or train your model, but those are not strict requirements otherwise. Here is an example of a Bernoulli distribution over the emissions (True, False).

```
>>> class BernoulliDistribution(Distribution):
...     def __init__(self, p):
...         self.name = 'BernoulliDistribution'
...         self.parameters = [p]
...     def log_probability(self, sample):
...         if sample:
...             return log(self.parameters[0])
...         else:
...             return log(1 - self.parameters[0])
...     def from_sample(self, items, weights=None):
...         if weights is None:
...             weights = numpy.ones_like(items, dtype=float)
...         self.parameters = [float(numpy.dot(items, weights)) / len(items)]
...     def sample(self):
...         return random.random() < self.parameters[0]
>>> bernoulli = BernoulliDistribution(0.5)
>>> exp(bernoulli.log_probability(True))
0.5
>>> sample = [bernoulli.sample() for i in xrange(10)]
>>> sample
[False, True, False, True, False, False, True, False, True, False]
>>> bernoulli.from_sample(sample)
>>> str(bernoulli)
BernoulliDistribution(0.4)
```