# Fleet IAM user (CDK)

One IAM user, `pokerbot-fleet`, for `cloud/aws/fleet.py`, `h2h_coordinator.py` and the
pilot scripts. It can do only what they do:
* describe subnets, security groups, images, instances, spot prices, launch templates;
* read the Deep Learning AMI parameter;
* create the `pokerbot-ssh` security group, its SSH rule and the key pairs;
* create launch templates and instant spot fleets;
* run GPU instances (`g4dn`, `g5`, `g6`, `g6e`) tagged `project=pokerbot`;
* terminate instances tagged `project=pokerbot`, and no others;
* use the bundle bucket `pokerbot-<account>`.

EC2 and SSM calls are limited to `us-east-1` and `us-east-2`.

```bash
npm install
npx cdk deploy            # with your admin credentials; no `cdk bootstrap` needed
```

Settings (defaults match `fleet.py`) go on the command line, e.g.
`npx cdk deploy -c regions=us-east-1,us-east-2 -c instanceTypes=g5.*,g6.* -c bucket=my-bucket`.

The stack makes no access key, so the secret never sits in CloudFormation. Make one,
and put it in its own CLI profile:

```bash
aws iam create-access-key --user-name pokerbot-fleet
aws configure --profile pokerbot-fleet
AWS_PROFILE=pokerbot-fleet python cloud/aws/fleet.py --status
```
