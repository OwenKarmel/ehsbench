For vr-leader-bench developer agent 12/13/26 from owen: 

# Observations

I think there are significant problems with VR leader bench, (though could be EHSbench itself). When I teleoperate through vr leader bench i notice: 
room looks different from what is in measured room
rebot contorts horribly while levatating the bottle (see image.png)
Menu is tilted up relative to vr operator and therefore difficult to use.

# Suspected cause:

The 3d room in issac sim should be passed along to vr-leader-bench in watch mode (wheras in demo mode it only streams through the images). I think rn you rebuild the scene in mujoco. That is not how it should work. Figure out how to actually pass through issac sim in true 3d.