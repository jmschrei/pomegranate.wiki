## Probability Distributions

pomegranate has natively implemented many distributions and kernel densities, and has made it extremely easy for you to define your own on the fly!

The current list of distributions, and their parameters, are as follows:


1. **UniformDistribution**( low, high, frozen=False )
1. **NormalDistribution**( mean, std, frozen=False )
1. **LogNormalDistribution**( mean, std, frozen=False )
1. **DiscreteDistribution**( character_dictionary, frozen=False )
1. **BetaDistribution**( alpha, beta, frozen=False )
1. **ExponentialDistribution**( rate, frozen=False )
1. **GammaDistribution**( rate, frozen=False )
1. **InverseGammaDistribution**( rate, frozen=False )
1. **ExtremeValueDistribution**( mu, sigma, epsilon, frozen=True )
1. **LambdaDistribution**( function, frozen=True )
1. **GaussianKernelDensity**( points, bandwidth=1, weights=None, frozen=False )
1. **UniformKernelDensity**( points, bandwidth=1, weights=None, frozen=False )
1. **TriangleKernelDensity**( points, bandwidth=1, weights=None, frozen=False )
1. **MixtureDistribution**( distributions, weights=None, frozen=True )
1. **MultivariateDistribution**( distributions, frozen=False )
1. **ConditionalDiscreteDistribution**( distributions, parent_distributions )
1. **MultivariateGaussianDistribution**( means, covariance, frozen=False )

All distributions except for MultivariateDistribution are univariate, meaning that they are only on points of a single dimension. MultivariateDistribution works on points of an arbitrary number of dimensions, but each dimension must be independent from the others. 

Each of these distributions have the following methods:

* Distribution.log_probability( symbol ): Calculate the log probability of an emission under this distribution
* Distribution.sample(): Return an emission randomly generated from this distribution
* Distribution.from_sample( items, weights=None ): Train the distribution without inertia, meaning that it will train on the new samples and throw away the old parameters completely.
* Distribution.\_\_str\_\_: Return a human readable version of the distribution, which can rebuild itself if executed.
* Distribution.freeze(): Freezes the distribution, making it so its parameters do not update during training
* Distribution.thaw(): Thaws a frozen distribution, making it so parameters will update during training again.
* Distribution.plot( n=1000, **kwargs ): Plot a random sample of n points from the sample. Takes in matplotlib style parameters 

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