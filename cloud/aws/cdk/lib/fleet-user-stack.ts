import { CfnOutput, Stack, StackProps } from "aws-cdk-lib";
import * as iam from "aws-cdk-lib/aws-iam";
import { Construct } from "constructs";

export interface FleetUserStackProps extends StackProps {
  /** IAM user name; its access key is made by hand (see README.md). */
  userName: string;
  /** Regions the fleet may launch in (fleet.py --regions). */
  regions: string[];
  /** The bundle bucket (fleet.py --bucket); the scripts create it if it is missing. */
  bucket: string;
  /** Instance types it may launch, IAM wildcards allowed (fleet.py --types). */
  instanceTypes: string[];
}

/**
 * The IAM user the fleet runner (cloud/aws/fleet.py), the h2h coordinator and the pilot
 * scripts run as: only the EC2, SSM and S3 calls they make, in the fleet regions.
 * Instances must carry project=pokerbot (every launch path tags them) and only those
 * can be terminated, so the user cannot touch anything else in the account.
 */
export class FleetUserStack extends Stack {
  constructor(scope: Construct, id: string, props: FleetUserStackProps) {
    super(scope, id, props);
    const { regions, bucket, instanceTypes } = props;
    const inRegions = { StringEquals: { "aws:RequestedRegion": regions } };
    const ec2Arn = (resource: string) =>
      regions.map((r) => `arn:${this.partition}:ec2:${r}:${this.account}:${resource}`);
    const tagged = { "aws:RequestTag/project": "pokerbot" };

    const policy = new iam.ManagedPolicy(this, "FleetPolicy", {
      managedPolicyName: `${props.userName}-policy`,
      description: "pokerbot spot fleet: launch, watch and terminate tagged GPU instances",
      statements: [
        // subnets, security groups, images, instances, spot prices, key pairs, launch templates
        new iam.PolicyStatement({
          sid: "Describe",
          actions: [
            "ec2:DescribeImages",
            "ec2:DescribeInstances",
            "ec2:DescribeInstanceStatus",
            "ec2:DescribeKeyPairs",
            "ec2:DescribeLaunchTemplates",
            "ec2:DescribeLaunchTemplateVersions",
            "ec2:DescribeSecurityGroups",
            "ec2:DescribeSpotPriceHistory",
            "ec2:DescribeSubnets",
            "ec2:DescribeVpcs",
            "ec2:DescribeFleets",
            "ec2:DescribeFleetInstances",
          ],
          resources: ["*"],
          conditions: inRegions,
        }),
        // the Deep Learning Base AMI id (a public parameter)
        new iam.PolicyStatement({
          sid: "AmiParameter",
          actions: ["ssm:GetParameter"],
          resources: regions.map(
            (r) => `arn:${this.partition}:ssm:${r}::parameter/aws/service/deeplearning/*`
          ),
        }),
        // the pokerbot-ssh security group (SSH from this machine) and the per-region key pair
        new iam.PolicyStatement({
          sid: "SshAccess",
          actions: [
            "ec2:CreateSecurityGroup",
            "ec2:AuthorizeSecurityGroupIngress",
            "ec2:CreateKeyPair",
          ],
          resources: [
            ...ec2Arn("security-group/*"),
            ...ec2Arn("vpc/*"),
            ...ec2Arn("key-pair/*"),
          ],
        }),
        // fleet.py makes a launch template version per run (pokerbot-fleet-<job>)
        new iam.PolicyStatement({
          sid: "LaunchTemplates",
          actions: ["ec2:CreateLaunchTemplate", "ec2:CreateLaunchTemplateVersion"],
          resources: ec2Arn("launch-template/*"),
        }),
        new iam.PolicyStatement({
          sid: "CreateFleet",
          actions: ["ec2:CreateFleet"],
          resources: ["*"],
          conditions: inRegions,
        }),
        // the instance: GPU types only, tagged project=pokerbot
        new iam.PolicyStatement({
          sid: "RunTaggedGpuInstances",
          actions: ["ec2:RunInstances"],
          resources: ec2Arn("instance/*"),
          conditions: {
            StringEquals: tagged,
            StringLike: { "ec2:InstanceType": instanceTypes },
          },
        }),
        // what an instance is launched from or into, and its root disk (the pilot and h2h
        // scripts tag only the instance) and spot request
        new iam.PolicyStatement({
          sid: "RunInstancesFrom",
          actions: ["ec2:RunInstances"],
          resources: [
            ...ec2Arn("volume/*"),
            ...ec2Arn("spot-instances-request/*"),
            ...regions.map((r) => `arn:${this.partition}:ec2:${r}::image/*`),
            ...ec2Arn("subnet/*"),
            ...ec2Arn("network-interface/*"),
            ...ec2Arn("security-group/*"),
            ...ec2Arn("key-pair/*"),
            ...ec2Arn("launch-template/*"),
          ],
        }),
        // tags only as part of a create call, never on existing resources
        new iam.PolicyStatement({
          sid: "TagOnCreate",
          actions: ["ec2:CreateTags"],
          resources: ec2Arn("*"),
          conditions: {
            StringEquals: {
              "ec2:CreateAction": [
                "RunInstances",
                "CreateFleet",
                "CreateLaunchTemplate",
                "CreateLaunchTemplateVersion",
                "CreateSecurityGroup",
                "CreateKeyPair",
              ],
            },
          },
        }),
        new iam.PolicyStatement({
          sid: "TerminateOwnInstances",
          actions: ["ec2:TerminateInstances"],
          resources: ec2Arn("instance/*"),
          conditions: { StringEquals: { "aws:ResourceTag/project": "pokerbot" } },
        }),
        // spot and EC2 Fleet need their service-linked roles once per account
        new iam.PolicyStatement({
          sid: "SpotServiceLinkedRoles",
          actions: ["iam:CreateServiceLinkedRole"],
          resources: ["*"],
          conditions: {
            StringEquals: {
              "iam:AWSServiceName": ["spot.amazonaws.com", "ec2fleet.amazonaws.com"],
            },
          },
        }),
        // the code bundle: create the bucket once, upload it, pre-sign it for the instances
        new iam.PolicyStatement({
          sid: "BundleBucket",
          actions: ["s3:CreateBucket", "s3:PutBucketPublicAccessBlock", "s3:ListBucket"],
          resources: [`arn:${this.partition}:s3:::${bucket}`],
        }),
        new iam.PolicyStatement({
          sid: "BundleObjects",
          actions: [
            "s3:GetObject",
            "s3:PutObject",
            "s3:AbortMultipartUpload",
            "s3:ListMultipartUploadParts",
          ],
          resources: [`arn:${this.partition}:s3:::${bucket}/*`],
        }),
      ],
    });

    const user = new iam.User(this, "FleetUser", {
      userName: props.userName,
      managedPolicies: [policy],
    });

    new CfnOutput(this, "UserName", { value: user.userName });
    new CfnOutput(this, "PolicyArn", { value: policy.managedPolicyArn });
  }
}
